"""A hand-written driver on the vector observations: follow the route, stop at red, keep a gap. Starting point for your own policy."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import numpy as np, streetloom

def driver(o):
    ego, route, obj = (np.asarray(o[k]) for k in ("ego", "route", "objects")); v = ego[:, 3]; t = route[:, 1]
    steer = np.clip(np.arctan2(2 * 2.8 * t[:, 1], (t ** 2).sum(1)) / .61 * 1.2, -1, 1); want = np.where(np.abs(route[:, 5, 1]) > 4, 4., 9.)
    lane = np.full(obj.shape[:2], 9.);  # sideways distance of every object from the planned path
    for i in range(obj.shape[1]): d = np.hypot(route[..., 0] - obj[:, i, None, 1], route[..., 1] - obj[:, i, None, 2]); lane[:, i] = d.min(1)
    ahead = (obj[..., 7] > 0) & (obj[..., 1] > 1) & (lane < np.where(obj[..., 0] == 2, 3., 2.3)); gap = np.where(ahead, np.hypot(obj[..., 1], obj[..., 2]) - obj[..., 5] / 2 - 2.4, 99).min(1)
    red = (ego[:, 9] > 1) & (ego[:, 10] > -.5) & (ego[:, 10] < v ** 2 / 5 + 3); a = np.clip((np.minimum(want, np.maximum(gap - 4, 0) * .6) - v) * .5, -1, 1); return np.stack([np.where(red, -.8, a), steer], 1)
if __name__ == "__main__":
    with streetloom.make(worlds=8, cameras=None, device="cpu", max_steps=2000) as env:
        o = env.reset(seed=0); crash = red = 0; metres = 0.
        for _ in range(4000): o, r, term, trunc, info = env.step(driver(o)); crash += int(term.sum()); red += int((info["flags"] & streetloom.RED_LIGHT > 0).sum()); metres += float(info["ego_before_reset"][:, 11].sum())
        print(f"{metres / 1000:.1f} km, {crash} crashes, {red} red lights run")
