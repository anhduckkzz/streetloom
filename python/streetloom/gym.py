"""streetloom for Gymnasium.

    import gymnasium, streetloom.gym
    env = gymnasium.make("streetloom/Drive-v0")                        # one world, state only: needs no GPU
    env = gymnasium.make_vec("streetloom/Drive-v0", num_envs=64)       # 64 worlds stepped together
    env = streetloom.gym.VectorEnv(64, cameras="front", width=128, height=72, outputs=("rgb",))

Every other keyword goes to streetloom.Env. Actions are (acceleration, steering) in [-1, 1]; an episode terminates on a crash, off the road or off the
route, and is truncated after `max_steps` or where the map ends. Observations are numpy copies you may keep. With device="cuda" they are torch tensors
on the GPU instead; `copy=False` then hands out the simulator's own images, which the next step overwrites."""
import gymnasium as gym, numpy as np
from gymnasium import spaces
from gymnasium.vector import AutoresetMode
from . import EGO, HIT_PERSON, HIT_STATIC, HIT_VEHICLE, OBJECTS, OFF_ROAD, OFF_ROUTE, RED_LIGHT, ROUTE, TRIP_END, Env

FLAGS = dict(hit_vehicle=HIT_VEHICLE, hit_person=HIT_PERSON, hit_static=HIT_STATIC, off_road=OFF_ROAD, off_route=OFF_ROUTE, red_light=RED_LIGHT, trip_end=TRIP_END)

def _space(env):
    def sensor_space(x):
        if isinstance(x, list):
            return spaces.Tuple(tuple(sensor_space(v) for v in x))
        dtype = np.dtype(str(x.dtype).split(".")[-1])
        bounds = np.iinfo(dtype) if dtype.kind in "iu" else None
        return spaces.Box(bounds.min if bounds else -np.inf, bounds.max if bounds else np.inf, tuple(x.shape[1:]), dtype)
    out = {k: sensor_space(v) for k, v in env._views.items()}
    out.update({k: sensor_space(v) for k, v in env._samples.items()})
    if env._boxes is not None:
        out["boxes"] = sensor_space(env._boxes)
    box = spaces.Box
    out.update(ego=box(-np.inf, np.inf, (len(EGO),), np.float32), route=box(-np.inf, np.inf, (ROUTE, 2), np.float32), objects=box(-np.inf, np.inf, OBJECTS, np.float32)); return spaces.Dict(out)
def _map_obs(x, fn):
    return tuple(fn(v) for v in x) if isinstance(x, (list, tuple)) else fn(x)

def _copy(x):
    return x.clone() if hasattr(x, "clone") else x.copy()

def _defaults(k):
    k = {"cameras": None, "device": "cpu", **k}
    if "auto_reset" in k: raise TypeError("choose autoreset_mode instead of auto_reset")
    return k

class VectorEnv(gym.vector.VectorEnv):
    """`autoreset_mode`: "NextStep" (Gymnasium's default: a finished world starts again on the following step, whose action it ignores and whose reward is 0),
    "SameStep" (it starts again at once; the last observation is in info["final_obs"]; steps on which a world finishes render twice) or
    "Disabled" (you call reset(options={"reset_mask": mask}))."""
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20, "autoreset_mode": AutoresetMode.NEXT_STEP}
    def __init__(self, num_envs=16, render_mode=None, autoreset_mode=AutoresetMode.NEXT_STEP, copy=True, **k):
        if render_mode not in (None, "rgb_array"): raise ValueError("render_mode must be None or 'rgb_array'")
        self.sim = Env(worlds=num_envs, auto_reset=False, **_defaults(k)); self.num_envs, self.render_mode, self.copy = num_envs, render_mode, copy
        if render_mode and "rgb" not in self.sim._views: self.sim.close(); raise ValueError("render_mode='rgb_array' needs a camera and the output 'rgb'")
        self.metadata = {**self.metadata, "render_fps": round(1 / self.sim.dt), "autoreset_mode": AutoresetMode(autoreset_mode)}; self.single_action_space = spaces.Box(-1, 1, (2,), np.float32); self.single_observation_space = _space(self.sim)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, num_envs); self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, num_envs); self._over = np.zeros(num_envs, bool); self._images = None
    def _obs(self, images=True):
        o = self.sim._look(images); self._images = o.get("rgb", self._images)
        return {k: _map_obs(v, _copy if self.copy else lambda x: x) if k in self.sim._views else v for k, v in o.items()}
    def _out(self, *a): c = self.sim._cuda; return tuple(c.torch.from_numpy(x).to(self.sim.device) for x in a) if c else a
    @staticmethod
    def _sane(actions):
        """In `streetloom.make` a row of nan means the built-in driver. A network that has diverged would be driven by it, and well, so here it is a mistake."""
        ok = np.isfinite(actions.detach().cpu().numpy() if hasattr(actions, "detach") else np.asarray(actions, np.float32))
        if not ok.all(): raise ValueError(f"the actions of the worlds {np.flatnonzero(~ok.reshape(len(ok), -1).all(1)).tolist()[:8]} are not numbers (nan or infinite): the network has diverged, or was given such numbers")
    @staticmethod
    def _facts(f, ego, steps): return {"flags": f, "steps": steps, "speed": ego[:, 3], "progress": ego[:, 11], **{k: f & b != 0 for k, b in FLAGS.items()}}
    def reset(self, *, seed=None, options=None):
        """`seed`: a number, or one for each world (None keeps that world's own sequence). `options`: {"reset_mask": worlds to start again}."""
        super().reset(seed=seed if seed is None or np.ndim(seed) == 0 else None); mask = (options or {}).get("reset_mask"); mask = np.ones(self.num_envs, bool) if mask is None else np.asarray(mask.cpu() if hasattr(mask, "cpu") else mask, bool)
        if mask.shape != (self.num_envs,) or not mask.any(): raise ValueError(f"reset_mask must have {self.num_envs} entries, and at least one of them true")
        if seed is None and self._first: seed = int(self.np_random.integers(2 ** 31))
        seeds = [None] * self.num_envs if seed is None else [int(seed) + i for i in range(self.num_envs)] if np.ndim(seed) == 0 else list(seed)
        if len(seeds) != self.num_envs: raise ValueError(f"{self.num_envs} worlds but {len(seeds)} seeds")
        for w in np.flatnonzero(mask):
            if seeds[w] is not None: self.sim._seeds[w] = int(seeds[w]) * 1_000_003; self.sim.episode[w] = 0
        if self.sim._cuda: self.sim._cuda.wait()
        self.sim._restart(np.flatnonzero(mask)); self._first = False; self._over &= ~mask; return self._obs(), {}
    _first = True
    def step(self, actions):
        self._sane(actions); mode = self.metadata["autoreset_mode"]; f, ego, reward, crash, cut = self.sim._advance(actions); info = self._facts(f, ego, self.sim.steps.copy()); done = crash | cut
        if mode == AutoresetMode.NEXT_STEP:
            if self._over.any():  # these worlds start again now; what they just did does not count
                o = self._over; self.sim._restart(np.flatnonzero(o)); reward[o] = 0; crash = crash & ~o; cut = cut & ~o
                for k, v in info.items(): v[o] = 0
            self._over = crash | cut
        elif mode == AutoresetMode.SAME_STEP and done.any():
            last = self._obs(); last = last if self.copy else {k: _map_obs(v, _copy) for k, v in last.items()}
            info = {**info, "final_obs": last, "_final_obs": done, "final_info": {k: v.copy() for k, v in info.items()}, "_final_info": done}
            if self.sim._cuda: self.sim._cuda.wait()
            self.sim._restart(np.flatnonzero(done))
        obs = self._obs(); return obs, *self._out(reward, crash, cut), info
    def render(self):
        """The first camera of every world."""
        if self.render_mode is None: return None
        return tuple(np.asarray(i.cpu() if hasattr(i, "cpu") else i) .copy() for i in (self._images[0] if isinstance(self._images, list) else self._images[:, 0]))
    def close_extras(self, **k): self.sim.close()

class DriveEnv(gym.Env):
    """One world. The arrays have no leading world axis; images are (cameras, height, width, ...)."""
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}
    def __init__(self, render_mode=None, **k):
        self.v = VectorEnv(1, render_mode=render_mode, autoreset_mode=AutoresetMode.DISABLED, **k); self.render_mode = render_mode; self.metadata = {"render_modes": ["rgb_array"], "render_fps": self.v.metadata["render_fps"]}
        self.action_space, self.observation_space = self.v.single_action_space, self.v.single_observation_space
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed); o, _ = self.v.reset(seed=seed); return {k: _map_obs(x, lambda v: v[0]) for k, x in o.items()}, {}
    def step(self, action):
        o, r, crash, cut, info = self.v.step(np.asarray(action.detach().cpu() if hasattr(action, "detach") else action, np.float32)[None]); return {k: _map_obs(x, lambda v: v[0]) for k, x in o.items()}, float(r[0]), bool(crash[0]), bool(cut[0]), {k: x[0].item() for k, x in info.items()}
    def render(self): return self.v.render()[0] if self.render_mode else None
    def close(self): self.v.close()

gym.register("streetloom/Drive-v0", entry_point="streetloom.gym:DriveEnv", vector_entry_point="streetloom.gym:VectorEnv")
