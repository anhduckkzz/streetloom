"""From a path to throttle and steering, for drivers that think in points instead of pedals: planners, language models, networks that predict where the car will be.

    action = streetloom.pilot.track(points, obs["ego"], speed=8)        # points (n, 2): metres ahead and to the left of the car
    action = streetloom.pilot.track(points, obs["ego"], dt=.5)          # points (worlds, n, 2), one for every half second: speed follows from their distances
    obs, *_ = env.step(action)
"""
import numpy as np

WHEELBASE = 2.8; LOCK = .61      # metres between the axles, and radians that the front wheels turn at full steering
def _numpy(a): return a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)

def along(path):
    """Metres along a path, for each of its points."""
    d = np.hypot(*np.diff(np.asarray(path, float)[:, :2], axis=0).T); return np.concatenate([[0.], np.cumsum(d)])
def nearest(path, x=0., y=0.):
    """How far along a path the place (x, y) is, and its distance to it."""
    p = np.asarray(path, float)[:, :2]; a, d = p[:-1], np.diff(p, axis=0); q = np.array([x, y]); k = np.clip(((q - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0, 1); far = np.hypot(*(a + d * k[:, None] - q).T); i = int(far.argmin()); s = along(p); return float(s[i] + k[i] * (s[i + 1] - s[i])), float(far[i])
def passed(path):
    """How many metres of a path lie behind the car: none or less while all of it is ahead. The path may begin behind the car, or end there."""
    p = np.asarray(path, float)[:, :2]; at = along(p); s, _ = nearest(p) if len(p) > 1 else (0., 0.)
    def way(a, b): d = b - a; n = float(np.hypot(*d)); return d / n if n > .3 else np.array([1., 0.])      # points that lie closer together have no direction: that of the car
    if s >= at[-1] - 1e-6: return float(at[-1] - p[-1] @ way(p[max(int(np.searchsorted(at, at[-1] - .5)) - 1, 0)], p[-1]))
    return s if s > 1e-6 else float(-p[0] @ way(p[0], p[min(int(np.searchsorted(at, .5)), len(p) - 1)]))
def steer(path, speed, look=None):
    """Steering in [-1, 1] that leads onto a path given in the car's frame. `look`: metres ahead at which the car aims; grows with the speed unless given."""
    p = np.asarray(path, float)[:, :2]; look = look or min(max(3.5, .9 * abs(speed)), 25.); s, _ = nearest(p, 0., 0.); at = along(p); t = min(s + look, at[-1]); x, y = (float(np.interp(t, at, p[:, k])) for k in (0, 1)); x += WHEELBASE / 2; r = x * x + y * y
    return float(np.clip(np.arctan(2 * y / max(r, 1.) * WHEELBASE) / LOCK, -1, 1))
def pedal(wanted, speed):
    """Throttle in [-1, 1], negative to brake, that brings the car to the speed `wanted`."""
    e = wanted - speed; return -1. if wanted < .05 and speed < .5 else float(np.clip(.08 + .45 * e if e > -.3 else .3 * e, -1, 1))
def track(points, ego, speed=None, dt=None, stop=False):
    """Throttle and steering, (worlds, 2), for each world's path. `points`: (n, 2) or (worlds, n, 2), metres ahead and to the left, nearest first; more columns are ignored. `ego`: as in the observations. Give `speed` in m/s, one or one for
    each world, or `dt`, the seconds between two points, of which the first is `dt` from now. `stop`: brake so as to stand at the last point."""
    ego = np.atleast_2d(_numpy(ego)); p = _numpy(points).astype(float); p = np.broadcast_to(p, (len(ego), *p.shape)) if p.ndim == 2 else p
    if p.ndim != 3 or len(p) != len(ego) or p.shape[1] < 1 or p.shape[2] < 2 or not np.isfinite(p).all(): raise ValueError(f"points are numbers of the shape (n, 2) or ({len(ego)}, n, 2)")
    if (speed is None) == (dt is None): raise ValueError("give either the speed or dt, the seconds between two points")
    if dt is not None and not dt > 0: raise ValueError("dt is more than 0")
    want = None if speed is None else np.broadcast_to(np.asarray(_numpy(speed), float), (len(ego),)); out = np.zeros((len(ego), 2), np.float32)
    for w, (q, e) in enumerate(zip(p[..., :2], ego)):
        v = float(e[3]); q = q if len(q) > 1 and dt is None else np.concatenate([[[0., 0.]], q]); s, _ = nearest(q); left = along(q)[-1] - s
        if dt is not None:
            n = min(len(q) - 1, max(1, round(1. / dt))); goal = float(along(q)[n]) / (n * dt); gone = passed(q[1:])      # mean speed over the next second
            if gone > 0: at = along(q[1:]); goal = max(float(at[n - 1]) - gone, 0.) / (n * dt); q = np.concatenate([[[0., 0.]], q[1:][at > gone]]); left = along(q)[-1] if len(q) > 1 else 0.      # the car is past the first points: they are not a way to go
        else: goal = float(want[w])
        need = v * v / (2 * max(left - .2, .05)) if stop else 0.      # m/s² it takes to stand there
        out[w] = -min(need / 8.4, 1.) if need > 2. else pedal(min(goal, (4. * max(left - .2, 0.)) ** .5) if stop else goal, v), steer(q, v) if left > .5 else 0.
    return out
