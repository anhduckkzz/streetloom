"""What real LiDARs and radars add to exact rays, as settings, and the row of numbers the simulator takes for each sensor."""
import math

REAL = dict(noise=.02, drop=.03, material=True, air=True, sweep=True, near=.3, divergence=(3., 1.5), own_car=None, multipath=True, stray=1e-4, resolution=.004, jitter=.01)
REAL_RADAR = dict(noise=.1, drop=.05, material=True, multipath=True, doppler=True, stray=.002, resolution=.1, near=.2)
# The simulator's car, half its length and width and its height: a sensor inside of it cannot look out through the body.
BODY = (2.35, 1., 1.5)

def settle(d):
    """Checks the settings of one LiDAR and fills in what follows from others."""
    n = d["beams"]; a = d["aside"] = [float(v) for v in d["aside"]] if d["aside"] is not None else [0.] * n
    if len(a) != n: raise ValueError(f"aside needs one angle for each of the {n} beams, not {len(a)}")
    if d["returns"] not in (1, 2): raise ValueError("returns must be 1 or 2")
    v = d["divergence"]; v = d["divergence"] = tuple(float(q) for q in v) if isinstance(v, (list, tuple)) else (float(v),) * 2
    if len(v) != 2 or not all(0 <= q <= 100 for q in v): raise ValueError("divergence is the width of a beam in milliradians, or its width and its height")
    if d["own_car"] is None: d["own_car"] = abs(d["x"]) > BODY[0] or abs(d["y"]) > BODY[1] or d["z"] > BODY[2]
def row(r):
    """`traits` and all that follows it, as `ls_create` wants them."""
    radar = "points" in r; wave = r["doppler"] if radar else bool(max(r["divergence"]) or r["returns"] > 1 or r["own_car"] or r["multipath"] or r["stray"])
    traits = r["material"] + 2 * r["air"] + 4 * r.get("sweep", False) + 8 * r.get("own_car", False) + 16 * r["multipath"] + 32 * wave
    return [traits, r["near"], *r.get("divergence", (0., 0.)), r.get("returns", 1), r["stray"], r["resolution"], r.get("jitter", 0.), 0.]
def beams(rays): return [v for r in rays for v in ([*r["angles"], *r["aside"]] if "angles" in r else [q[i] for i in (0, 1) for q in r["cone"]])]

def axes(sensor):
    """Where a LiDAR or radar looks: a 3 x 3 matrix whose columns are its forward, left and up in the frame of the car. `points @ axes(sensor).T + [x, y, z]` brings its points there."""
    import numpy as np
    (sy, cy), (sp, cp), (sr, cr) = ((np.sin(a), np.cos(a)) for a in (np.radians(float(sensor.get(k) or 0.)) for k in ("yaw", "pitch", "roll"))); l, u = np.array([-sy, cy, 0.]), np.array([-cy * sp, -sy * sp, cp])
    return np.stack([[cy * cp, sy * cp, sp], l * cr + u * sr, u * cr - l * sr], 1)
def cloud(obs, lidars, world=0):
    """What all LiDARs of one world see, as one cloud: (points, tags). Points are (n, 4): metres forward, left and up from the point of the road below the car, and the intensity; rays without an echo are left out. Tags are (n, 2): class, instance. `obs` counts from each sensor and in its own axes; `lidars` is `env.lidars`, which says where they sit and how they are turned. Tensors stay tensors."""
    import numpy as np
    many = isinstance(obs["lidar"], list); P, T = ([v[world] for v in (obs[k] if many else [obs[k]])] for k in ("lidar", "lidar_tag")); out, tags = [], []
    if len(P) != len(lidars): raise ValueError(f"the observation has {len(P)} LiDARs, the list {len(lidars)}")
    for p, t, l in zip(P, T, lidars):
        ok = p[:, 3] > 0; q = p[ok]; R, at = axes(l).T, np.array([float(l[k]) for k in "xyz"]); q = q.copy() if isinstance(q, np.ndarray) else q.clone()
        if not isinstance(q, np.ndarray): R, at = q.new_tensor(R), q.new_tensor(at)
        q[:, :3] = q[:, :3] @ R + at; out.append(q); tags.append(t[ok])
    if isinstance(out[0], np.ndarray): return np.concatenate(out), np.concatenate(tags)
    import torch; return torch.cat(out), torch.cat(tags)
def layout(lidar, dt=.05):
    """What a LiDAR's points are, in the order in which they come. A dict of arrays, one value for each point: `ring` (0 is the highest beam), `column`, `echo` (0 the strongest, 1 the last), `time` (seconds since the
    turn began, all 0 without `sweep`), `azimuth` (degrees to the left) and `elevation`. `lidar`: one of `env.lidars`; `dt`: `env.dt`."""
    import numpy as np
    n, m, e = lidar["beams"], int(lidar["steps"]), lidar["returns"]; echo, ring, column = (a.reshape(-1) for a in np.mgrid[0:e, 0:n, 0:m]); c = (column + .5) / m
    return dict(ring=ring, column=column, echo=echo, time=c * dt * bool(lidar["sweep"]), azimuth=(lidar["start"] - c * lidar["fov"] - np.asarray(lidar["aside"])[ring] + 180) % 360 - 180, elevation=np.asarray(lidar["angles"])[ring])
