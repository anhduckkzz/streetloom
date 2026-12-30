"""The sensors of a car that are neither cameras nor rays: inertial unit, satellite receiver and wheel speeds, with the errors of real ones.

    env = streetloom.make(sensors=["inertial", "gnss", "wheels"])                       # obs["inertial"], ...
    env = streetloom.make(sensors={"gnss": streetloom.sensors.Gnss(error=.02, drift=5.)})   # a receiver of your own

The errors depend only on the seed, the episode and the step, so the same drive gives the same readings, also after going back to a kept moment. The defaults are typical of automotive parts; they are not measured on one device.
"""
import ctypes as C, math
import numpy as np

GRAVITY = 9.81; _BLOCK = 512
INERTIAL = ("ahead", "left", "up", "roll_rate", "pitch_rate", "yaw_rate"); GNSS = ("x", "y", "z", "v_x", "v_y", "accuracy", "age"); WHEELS = ("front_left", "front_right", "rear_left", "rear_right", "steering")

class _Luck:
    """Normal numbers for each step of an episode, `n` of them, and `m` walks that start at 0 and move by one each step, as if every step had been counted."""
    def __init__(self, key, n, m, keep=1.): self.key, self.n, self.m, self.keep, self.white, self.walk = key, n, m, keep, [], []
    def _more(self):
        r = np.random.default_rng([*self.key, len(self.white)]); self.white.append(r.standard_normal((_BLOCK, self.n))); s = r.standard_normal((_BLOCK, self.m)); at = self.walk[-1][-1] if self.walk else r.standard_normal(self.m) if self.keep < 1 else np.zeros(self.m)
        out = np.empty_like(s); k = math.sqrt(1 - self.keep ** 2) if self.keep < 1 else 1.
        for i in range(_BLOCK): at = self.keep * at + k * s[i]; out[i] = at
        self.walk.append(out)
    def __getitem__(self, step):
        while step >= _BLOCK * len(self.white): self._more()
        return self.white[step // _BLOCK][step % _BLOCK], self.walk[step // _BLOCK][step % _BLOCK]

class _Sensor:
    fields = (); _id = 0
    def _begin(self, env, w): raise NotImplementedError
    def __call__(self, env, obs):
        """One row for each world."""
        out = np.stack([self._one(env, w) for w in range(env.worlds)]).astype(np.float32); return env._cuda.torch.from_numpy(out).to(env.device) if getattr(env, "_cuda", None) else out
    def _one(self, env, w):
        key = (int(env._seeds[w]) % 2 ** 63, int(env.episode[w]), w, self._id); all = self.__dict__.setdefault("_state", {}); s = all.get((id(env), w))
        if s is None or s["key"] != key: s = all[id(env), w] = dict(key=key, **self._begin(env, key))
        return self._read(env, w, int(env.steps[w]), s)

def readings(env, world=0):
    """What the car itself knows, without errors: speed of each wheel's tread in m/s (front left, front right, rear left, rear right), the weight on each in newtons, and whether something is above the car, such as a tunnel or a bridge."""
    v = np.zeros(9); env._ok(env._lib.ls_wheels(env._h, world, v.ctypes.data)); return dict(speed=v[:4], load=v[4:8], covered=bool(v[8]))

class Inertial(_Sensor):
    """What an inertial unit in the car reads: force per kilogram ahead, left and up in m/s² (at rest gravity, upwards), and turning about these axes in rad/s. `noise`: density, m/s²/√Hz and rad/s/√Hz. `bias`: offset when switched on. `drift`: how far the offset wanders in the square root of a second."""
    fields = INERTIAL; _id = 1
    def __init__(self, noise=(1.2e-3, 1e-4), bias=(.05, 2e-3), drift=(1e-3, 2e-5)): self.noise, self.bias, self.drift = noise, bias, drift
    def _begin(self, env, key): r = np.random.default_rng([*key, 0, 1]); return dict(luck=_Luck(key, 6, 6), start=r.standard_normal(6) * np.repeat(self.bias, 3), poses={})
    def _read(self, env, w, step, s):
        from .dataset import turned
        e = env.world(w).ego; row = env._ego[w]; R = turned(e.yaw, e.slope, e.bank); s["poses"][step] = R; before = s["poses"].get(step - 1); s["poses"].pop(step - 4000, None); c, n = math.cos(e.yaw), math.sin(e.yaw); a, b = float(row[4]), float(row[3] * row[12])
        rate = np.zeros(3)
        if before is not None: d = before.T @ R; rate = np.array([d[2, 1] - d[1, 2], d[0, 2] - d[2, 0], d[1, 0] - d[0, 1]]) / 2 / env.dt
        white, walk = s["luck"][step]; return np.concatenate([R.T @ np.array([a * c - b * n, a * n + b * c, GRAVITY]), rate]) + s["start"] + np.repeat(self.noise, 3) / math.sqrt(env.dt) * white + np.repeat(self.drift, 3) * math.sqrt(env.dt) * walk

class Gnss(_Sensor):
    """What a satellite receiver reports: place in the coordinates of `env.world(w).ego`, speed along x and y in m/s, the accuracy it believes in, and the age of the reading in seconds. `error`: metres to the side, half as much again in height,
    which wander over `drift` seconds. `rate`: readings a second. In tunnels and under bridges there is none: the last one stays and grows old."""
    fields = GNSS; _id = 2
    def __init__(self, error=1., drift=60., noise=.05, speed_noise=.05, rate=10.): self.error, self.drift, self.noise, self.speed_noise, self.rate = error, drift, noise, speed_noise, rate
    def _begin(self, env, key): return dict(luck=_Luck(key, 5, 3, min(math.exp(-env.dt / self.drift), .999999)), fixes={})
    def _read(self, env, w, step, s):
        every = max(round(1 / self.rate / env.dt), 1)
        if step % every == 0:
            e = env.world(w).ego
            if readings(env, w)["covered"]: s["fixes"].pop(step, None)
            else:
                white, walk = s["luck"][step]; up = np.array([1, 1, 1.5]); at = np.array([e.x, e.y, e.z]) + up * (self.error * walk + self.noise * white[:3]); v = env._ego[w]; c, n = math.cos(e.yaw), math.sin(e.yaw)
                s["fixes"][step] = np.array([*at, v[3] * c - v[13] * n + self.speed_noise * white[3], v[3] * n + v[13] * c + self.speed_noise * white[4], math.hypot(self.error, self.noise)])
        last = max((k for k in s["fixes"] if k <= step), default=None)
        if last is None: return np.array([np.nan] * 6 + [np.inf])
        if len(s["fixes"]) > 4000: del s["fixes"][min(s["fixes"])]
        return np.append(s["fixes"][last], (step - last) * env.dt)

class Wheels(_Sensor):
    """Speed of each wheel in m/s as the brakes' sensors count it, and the angle of the front wheels in radians. A wheel that spins or locks shows it. `teeth`: marks per turn. `scale`: how far the assumed radius of each wheel is off, as a share. `steering`: offset of the steering angle in radians."""
    fields = WHEELS; _id = 3
    def __init__(self, teeth=96, scale=.004, steering=.002): self.teeth, self.scale, self.steering = teeth, scale, steering
    def _begin(self, env, key): r = np.random.default_rng([*key, 0, 1]); return dict(scale=1 + self.scale * r.standard_normal(4), offset=self.steering * r.standard_normal(), phase=r.random((_BLOCK, 4)))
    def _read(self, env, w, step, s):
        mark = 2 * math.pi * .31 / self.teeth / env.dt; v = readings(env, w)["speed"]; return np.append(np.floor(v / mark + s["phase"][step % _BLOCK]) * mark * s["scale"], env._ego[w][5] + s["offset"])
