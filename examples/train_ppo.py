"""Learns to drive from scratch with PPO (plain torch, one file), on the state observations: no camera, no GPU needed for the simulator.

    python examples/train_ppo.py                       # train, then compare with the hand-written driver
    python examples/train_ppo.py --eval policy.pt      # only compare

The policy sees what a planner sees: own motion, 80 m of route, the light, and the nearest vehicles and people. It learns to steer, to keep its speed,
to stop at red and not to hit anyone. Traffic, routes and lights differ in every episode; the evaluation uses seeds that training never saw."""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn as nn, streetloom
from gymnasium.vector import AutoresetMode
from streetloom.gym import VectorEnv
from drive import driver

NEAR = 16
def reward(ego, flags):
    """Metres of progress, less for speeding, leaving the lane, jerking the wheel or the brakes, and a price for every fault."""
    fault = flags & (streetloom.HIT_VEHICLE | streetloom.HIT_PERSON | streetloom.HIT_STATIC | streetloom.OFF_ROAD | streetloom.OFF_ROUTE) != 0; over = np.maximum(ego[:, 3] - ego[:, 8] * 1.05, 0)
    return ego[:, 11] - .1 * over - .05 * np.abs(ego[:, 6]) - .004 * np.abs(ego[:, 4]) - .02 * ego[:, 5] ** 2 - 20. * fault - 10. * (flags & streetloom.RED_LIGHT != 0)
def features(o):
    """Everything roughly within [-1, 1]. Returns (worlds, 57) and (worlds, NEAR, 9)."""
    e, r, b = o["ego"], o["route"], o["objects"][:, :NEAR]; light = np.eye(4, dtype=np.float32)[e[:, 9].astype(int)]; here = light[:, 1:].any(1)
    own = np.stack([e[:, 3] / 15, e[:, 4] / 8, e[:, 5], e[:, 6] / 2, e[:, 7], np.minimum(e[:, 8], 20) / 15, (e[:, 3] - np.minimum(e[:, 8], 20)) / 10, np.where(here, np.clip(e[:, 10], -5, 60) / 60, 1), np.where(here, e[:, 3] ** 2 / np.maximum(e[:, 10], 1) / 10, 0).clip(0, 3)], 1)
    seen = (b[..., 7] > 0) & (np.hypot(b[..., 1], b[..., 2]) < 70); yaw = b[..., 3]; ob = np.stack([b[..., 0] == 1, b[..., 0] == 2, b[..., 1] / 40, b[..., 2] / 20, np.cos(yaw), np.sin(yaw), b[..., 4] / 15, b[..., 5] / 10, seen], -1) * seen[..., None]
    return np.concatenate([own, light, (r / 40).reshape(len(r), -1), np.tanh(r[:, :4, 1])], 1).astype(np.float32), ob.astype(np.float32)
class Net(nn.Module):
    def __init__(self, own=57, obj=9, width=256, actor=True):
        super().__init__(); self.each = nn.Sequential(nn.Linear(obj + own, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU()); self.body = nn.Sequential(nn.Linear(own + 128, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh()); self.out = nn.Linear(width, 2 if actor else 1)
        nn.init.orthogonal_(self.out.weight, .01 if actor else 1.); nn.init.zeros_(self.out.bias)
        if actor: self.log_std = nn.Parameter(torch.full((2,), -.7)); self.out.bias.data[0] = .3
    def forward(self, own, obj):  # every object is judged on its own, given the route; the strongest answer of each kind counts, whatever the order
        k = self.each(torch.cat([obj, own[:, None].expand(-1, obj.shape[1], -1)], -1)) * obj[..., -1:]; return self.out(self.body(torch.cat([own, k.amax(1)], 1)))

def evaluate(act, worlds=64, steps=2000, seed=10 ** 6, **k):
    """Drives every world for `steps`. Returns km, faults per km by kind, mean speed."""
    env = VectorEnv(worlds, autoreset_mode=AutoresetMode.SAME_STEP, max_steps=10 ** 9, **k); o, _ = env.reset(seed=seed); m = 0.; n = {}
    for _ in range(steps):
        o, _, _, _, i = env.step(act(o)); i = i.get("final_info", i); m += float(i["progress"].sum())
        for f in streetloom.gym.FLAGS: n[f] = n.get(f, 0) + int(i[f].sum())
    env.close(); km = m / 1e3; return dict(km=km, speed=m / (worlds * steps * .05), crashes=sum(v for f, v in n.items() if f not in ("red_light", "trip_end")), **n)
def report(name, r): print(f"  {name:<24} {r['km']:6.1f} km at {r['speed']:4.1f} m/s, {r['crashes']:4d} crashes ({r['crashes'] / max(r['km'], 1e-3):6.2f} per km), {r['red_light']:4d} red lights run   " + ", ".join(f"{k} {r[k]}" for k in ("hit_vehicle", "hit_person", "hit_static", "off_road", "off_route") if r[k]), flush=True)
def policy(net, dev):
    def act(o):
        with torch.no_grad(): return net(*(torch.from_numpy(x).to(dev) for x in features(o))).clamp(-1, 1).cpu().numpy()
    return act

def train(a, dev):
    torch.manual_seed(a.seed); env = VectorEnv(a.worlds, autoreset_mode=AutoresetMode.SAME_STEP, reward=reward, max_steps=600, vehicles=a.vehicles, pedestrians=a.pedestrians); pi, vf = Net().to(dev), Net(actor=False).to(dev); par = [*pi.parameters(), *vf.parameters()]; opt = torch.optim.Adam(par, a.lr, eps=1e-5)
    T, N = a.rollout, a.worlds; put = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(dev); own, obj = features(env.reset(seed=a.seed)[0]); updates = a.steps // (T * N); t0 = time.perf_counter(); B = {k: torch.zeros((T, N, *s), device=dev) for k, s in dict(own=own.shape[1:], obj=obj.shape[1:], act=(2,), logp=(), val=(), rew=(), end=()).items()}; tally = np.zeros(5)
    for u in range(updates):
        for g in opt.param_groups: g["lr"] = a.lr * (1 - .9 * u / updates)
        for t in range(T):
            with torch.no_grad(): B["own"][t], B["obj"][t] = put(own), put(obj); d = torch.distributions.Normal(pi(B["own"][t], B["obj"][t]), pi.log_std.exp()); x = d.sample(); B["act"][t], B["logp"][t], B["val"][t] = x, d.log_prob(x).sum(-1), vf(B["own"][t], B["obj"][t])[:, 0]
            o, r, term, cut, info = env.step(x.clamp(-1, 1).cpu().numpy()); r = r * .1; done = term | cut; i = info.get("final_info", info); tally += [i["progress"].sum(), term.sum(), i["red_light"].sum(), N, r.sum()]
            if cut.any():  # the road goes on after a cut: add what the critic expects from there
                with torch.no_grad(): r = r + a.gamma * vf(*map(put, features(info["final_obs"])))[:, 0].cpu().numpy() * cut
            B["rew"][t], B["end"][t] = put(r), put(done.astype(np.float32)); own, obj = features(o)
        with torch.no_grad():
            nxt = vf(put(own), put(obj))[:, 0]; adv = torch.zeros_like(B["rew"]); g = torch.zeros(N, device=dev)
            for t in reversed(range(T)): go = 1 - B["end"][t]; g = B["rew"][t] + a.gamma * nxt * go - B["val"][t] + a.gamma * a.lam * go * g; adv[t] = g; nxt = B["val"][t]
            ret = adv + B["val"]
        F = {k: v.flatten(0, 1) for k, v in dict(B, adv=adv, ret=ret).items()}
        for _ in range(a.epochs):
            for i in torch.randperm(T * N, device=dev).split(a.batch):
                d = torch.distributions.Normal(pi(F["own"][i], F["obj"][i]), pi.log_std.exp()); lr = d.log_prob(F["act"][i]).sum(-1) - F["logp"][i]; ad = F["adv"][i]; ad = (ad - ad.mean()) / (ad.std() + 1e-8); ratio = lr.exp()
                loss = -torch.min(ratio * ad, ratio.clamp(.8, 1.2) * ad).mean() + .5 * (vf(F["own"][i], F["obj"][i])[:, 0] - F["ret"][i]).pow(2).mean() - a.entropy * d.entropy().sum(-1).mean()
                opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(par, .5); opt.step()
            if (-lr).mean() > .03: break
        if (u + 1) % a.log == 0 or u + 1 == updates:
            km = tally[0] / 1e3; s = (u + 1) * T * N; print(f"  {s / 1e6:5.2f} M steps, {time.perf_counter() - t0:5.0f} s: {tally[0] / tally[3] / .05:4.1f} m/s, {tally[1] / km:6.2f} crashes and {tally[2] / km:5.2f} red lights per km, reward {tally[4] / tally[3] * 200:6.2f} per 10 s, noise {pi.log_std.exp().mean().item():.2f}", flush=True); tally[:] = 0
            torch.save(pi.state_dict(), a.out)
    env.close(); return pi

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--steps", type=int, default=20_000_000); p.add_argument("--worlds", type=int, default=256); p.add_argument("--rollout", type=int, default=64); p.add_argument("--batch", type=int, default=2048); p.add_argument("--epochs", type=int, default=4); p.add_argument("--lr", type=float, default=5e-4); p.add_argument("--gamma", type=float, default=.99); p.add_argument("--lam", type=float, default=.95); p.add_argument("--entropy", type=float, default=.002)
    p.add_argument("--vehicles", type=int, default=40); p.add_argument("--pedestrians", type=int, default=30); p.add_argument("--seed", type=int, default=1); p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); p.add_argument("--out", default="policy.pt"); p.add_argument("--eval", metavar="FILE"); p.add_argument("--log", type=int, default=20); a = p.parse_args(); dev = torch.device(a.device)
    if a.eval: pi = Net().to(dev); pi.load_state_dict(torch.load(a.eval, map_location=dev, weights_only=True))
    else: print(f"training on {dev}: {a.steps / 1e6:.1f} M steps in {a.worlds} worlds"); pi = train(a, dev)
    k = dict(vehicles=a.vehicles, pedestrians=a.pedestrians); print("streets never seen in training, 64 worlds x 100 s:")
    report("learned", evaluate(policy(pi, dev), **k)); report("hand-written driver", evaluate(driver, **k)); rng = np.random.default_rng(0); report("random actions", evaluate(lambda o: rng.uniform(-1, 1, (64, 2)).astype(np.float32), **k))
