"""Point cloud maps: what survey cars collect and HD maps are drawn from, here with the class of every point and the finished map as the truth.

    env = streetloom.make(map="hills", lidar=dict(real=True), cameras=None); m = streetloom.pointmap.build(env, seconds=60)
    m.save("hills.las")            # or .pcd, .ply; metres of the map file, the same as in env.map.save("hills.xodr")
    t = m.top(cell=.05); t.save("tile")      # seen from above: tile_intensity.png, tile_height.png, tile_class.png, each with a world file

Moving things are left out unless asked for. With `real=True` the intensity depends on the surface, and paint stands out from the road."""
import math, struct
import numpy as np

MOVING = (12, 13, 14, 15, 16, 18, 19); GROUND = (1, 2, 10, 24)
_ASPRS = {1: 11, 24: 11, 2: 2, 10: 2, 9: 5, 3: 6, 23: 9, 26: 17, 28: 1, 4: 1, 5: 1}           # numbers of the ASPRS for .las: 2 ground, 5 vegetation, 6 building, 9 water, 11 road, 17 bridge, 1 anything else

class PointMap:
    """`points` (n, 3), `intensity` 0 to 1, `classes` as in the output `semantic`, `instance`, `color` (n, 3) if there were cameras, `path` of the car."""
    def __init__(self, points, intensity, classes, instance, color=None, path=None): self.points, self.intensity, self.classes, self.instance, self.color, self.path = points, intensity, classes, instance, color, path
    def __len__(self): return len(self.points)
    def __repr__(self): return f"<PointMap: {len(self):,} points, {' x '.join(f'{v:.0f}' for v in np.ptp(self.points, axis=0)) if len(self) else 0} m>"
    def only(self, keep): return PointMap(*(None if a is None else a[keep] for a in (self.points, self.intensity, self.classes, self.instance, self.color)), self.path)
    def thin(self, cell=.05):
        """One point for each cube of this size, the first that fell into it."""
        k = np.floor(self.points / cell).astype(np.int64); k -= k.min(0); n = k.max(0) + 1; i = np.unique((k[:, 0] * n[1] + k[:, 1]) * n[2] + k[:, 2], return_index=True)[1]; return self.only(np.sort(i))
    def save(self, path):
        """.las (1.2, classes of the ASPRS), .pcd or .ply (binary, our classes)."""
        n, p, c = len(self), self.points, self.color if self.color is not None else np.repeat((self.intensity * 255).astype(np.uint8)[:, None], 3, 1); end = path.rsplit(".", 1)[-1].lower()
        if end == "las":
            lo, hi, s = p.min(0), p.max(0), .001; off = np.floor(lo); r = np.zeros(n, np.dtype([("p", "<i4", 3), ("i", "<u2"), ("f", "u1"), ("c", "u1"), ("a", "i1"), ("u", "u1"), ("s", "<u2"), ("rgb", "<u2", 3)])); r["p"] = np.round((p - off) / s); r["i"] = np.clip(self.intensity * 65535, 0, 65535); r["f"] = 9; t = np.ones(256, np.uint8); t[list(_ASPRS)] = list(_ASPRS.values()); r["c"] = t[self.classes]; r["rgb"] = c.astype(np.uint16) * 257
            head = b"LASF" + struct.pack("<HHIHH8sBB32s32sHHHIIBHI5I", 0, 0, 0, 0, 0, bytes(8), 1, 2, b"Streetloom", b"Streetloom", 1, 2026, 227, 227, 0, 2, 26, n, n, 0, 0, 0, 0) + struct.pack("<12d", s, s, s, *off, hi[0], lo[0], hi[1], lo[1], hi[2], lo[2]); body = r
        elif end in ("pcd", "ply"):
            r = np.zeros(n, np.dtype([("p", "<f4", 3), ("i", "<f4"), ("c", "<i4"), ("k", "<i4")] + ([("rgb", "u1", 3)] if end == "ply" else [("rgb", "<u4")]))); r["p"], r["i"], r["c"], r["k"] = p, self.intensity, self.classes, self.instance; q = c.astype(np.uint32); r["rgb"] = c if end == "ply" else q[:, 0] << 16 | q[:, 1] << 8 | q[:, 2]; body = r
            head = (f"# .PCD v0.7\nVERSION 0.7\nFIELDS x y z intensity label instance rgb\nSIZE 4 4 4 4 4 4 4\nTYPE F F F F I I U\nCOUNT 1 1 1 1 1 1 1\nWIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n" if end == "pcd" else f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n" + "".join(f"property {t} {k}\n" for t, k in (("float", "x"), ("float", "y"), ("float", "z"), ("float", "intensity"), ("int", "label"), ("int", "instance"), ("uchar", "red"), ("uchar", "green"), ("uchar", "blue"))) + "end_header\n").encode()
        else: raise ValueError("a point cloud is saved as .las, .pcd or .ply")
        with open(path, "wb") as f: f.write(head); f.write(body.tobytes())
        return path
    def top(self, cell=.05, box=None, high=.4):
        """The ground from above. `box`: (left, bottom, right, top) in metres of the map; `high`: only points up to so much above the lowest around them."""
        g = self.only(np.isin(self.classes, GROUND)); p = g.points
        if box is None: box = (*np.floor(p[:, :2].min(0)), *np.ceil(p[:, :2].max(0)))
        W, H = (math.ceil((box[k + 2] - box[k]) / cell - 1e-9) for k in (0, 1))
        if W * H > 4e8: raise ValueError(f"{W} x {H} pixels are too many: take a smaller box or larger cells")
        x, y = np.floor((p[:, 0] - box[0]) / cell).astype(int), np.floor((box[3] - p[:, 1]) / cell).astype(int); ok = (x >= 0) & (x < W) & (y >= 0) & (y < H); i = y[ok] * W + x[ok]; z = p[ok, 2]; low = np.full(W * H, np.inf); np.minimum.at(low, i, z); near = z <= low[i] + high; i, z = i[near], z[near]; n = np.bincount(i, minlength=W * H); some = np.maximum(n, 1)
        c = g.classes[ok][near]; line = np.bincount(i[c == 24], minlength=W * H); cls = np.zeros(W * H, np.uint8); cls[i] = c; cls[line * 2 >= some] = 24; cls[(line * 2 < some) & (cls == 24)] = 1; cls[n == 0] = 0; f = lambda a: a.reshape(H, W); return Top(f(np.bincount(i, g.intensity[ok][near], W * H) / some), f(np.where(n > 0, low, np.nan)), f(cls), f(n), box, cell)
class Top:
    """Pictures from above, north up: `intensity`, `height` (nan: nothing there), `classes`, `count`."""
    def __init__(self, intensity, height, classes, count, box, cell): self.intensity, self.height, self.classes, self.count, self.box, self.cell = intensity, height, classes, count, box, cell
    def pixel(self, p): """Pixels of places on the map."""; p = np.asarray(p, float); return np.stack([(p[..., 0] - self.box[0]) / self.cell, (self.box[3] - p[..., 1]) / self.cell], -1)
    def save(self, name):
        """Three .png with a world file each, which maps in GIS programs need: intensity (8 bit), height (16 bit, centimetres above the lowest), class."""
        from .labels import png16
        from PIL import Image
        top = np.percentile(self.intensity[self.count > 0], 99.5) if (self.count > 0).any() else 1.; Image.fromarray(np.clip(self.intensity / max(top, 1e-6) * 255, 0, 255).astype(np.uint8)).save(name + "_intensity.png"); Image.fromarray(self.classes).save(name + "_class.png"); z = self.height; low = float(np.nanmin(z)) if np.isfinite(z).any() else 0.; out = [name + k for k in ("_intensity.png", "_height.png", "_class.png")]
        with open(name + "_height.png", "wb") as f: f.write(png16(np.where(np.isfinite(z), np.clip((np.nan_to_num(z) - low) * 100 + 1, 1, 65535), 0).round().astype(np.uint16)))
        for f in out:
            with open(f[:-3] + "pgw", "w") as o: o.write("\n".join(f"{v:.6f}" for v in (self.cell, 0, 0, -self.cell, self.box[0] + self.cell / 2, self.box[3] - self.cell / 2)) + "\n")
        return out

def build(env, seconds=60., policy=None, every=5, cell=.05, moving=False, far=60., world=0, seed=None):
    """Drives and joins the LiDAR sweeps to one map, with the exact place of the car. `every`: steps between two sweeps; `cell`: one point for each cube of this size; `moving`: also vehicles and people; `far`: metres from the sensor. Ends early when the drive ends. Cameras, if any, give the colours."""
    from .dataset import _host, turned; from ._rangers import axes
    if not env.lidars: raise ValueError("a point map needs a LiDAR: make(lidar=True)")
    obs = env.reset(seed=seed) if seed is not None else None; w = env.world(world); rows = []; path = []; off = np.array([*w.origin, 0.]); last = None; first = int(env.episode[world])
    for i in range(int(seconds / env.dt)):
        due = i % every == 0; out = env.step(policy(obs) if policy else None, images=due); obs = out[0]
        if int(env.episode[world]) != first: break                                                          # a new drive has begun
        if not due: continue
        w._stale = True; g = w.ego; at = np.array([g.x, g.y, g.z])
        if last is not None: at[:2] = last[:2] + (at[:2] - last[:2] + w.size / 2) % w.size - w.size / 2      # the city repeats
        last = at; R = turned(g.yaw, g.slope, g.bank); many = isinstance(obs["lidar"], list); path.append(at - off)
        for k, l in enumerate(env.lidars):
            p, t = (_host((obs[n][k] if many else obs[n])[world]) for n in ("lidar", "lidar_tag")); p = np.concatenate([p[:, :3].astype(float) @ axes(l).T, p[:, 3:]], 1); ok = p[:, :3].any(1) & (np.linalg.norm(p[:, :3], axis=1) < far)
            if not moving: ok &= ~np.isin(t[:, 0], MOVING)
            ok &= t[:, 1] != g.id                                                                              # nor the car itself
            ok &= ~_through(p[:, :3], (l["x"], l["y"], l["z"]), g)
            q = p[ok, :3].astype(float) + [l["x"], l["y"], l["z"]]; rows.append((q @ R.T + at - off, p[ok, 3], t[ok, 0].astype(np.uint8), t[ok, 1].astype(np.int32), _colors(env, obs, world, q) if env.camera_list and "rgb" in obs and "depth" in obs else None))
        if len(rows) > 24: rows = [_join(rows, cell)]
    if not rows: raise RuntimeError("the drive ended before the first sweep")
    p, a, c, k, rgb = _join(rows, cell); return PointMap(p, a, c, k, rgb, np.array(path))
def _through(p, at, car):
    """Which points were seen through the car the sensor stands on: its panes mirror the road, which then seems to lie below itself. Surveyors cut these beams out too."""
    x, y, z = .36 * car.length, car.width / 2, car.height; lo, hi = np.array([-x, -y, .5 * z]) - at, np.array([x, y, z]) - at      # where the panes are
    if (lo < 0).all() and (hi > 0).all(): return np.zeros(len(p), bool)                                        # a sensor in the bumper
    with np.errstate(divide="ignore", invalid="ignore"): a, b = lo / p, hi / p; near, far = np.nanmax(np.minimum(a, b), 1), np.nanmin(np.maximum(a, b), 1)
    return (near < far) & (far > 0) & (near < 1)
def _join(rows, cell): m = PointMap(*(np.concatenate(v) if v[0] is not None else None for v in zip(*rows))).thin(cell); return m.points, m.intensity, m.classes, m.instance, m.color
def _colors(env, obs, world, p):
    """What the cameras see at each point; grey where none does."""
    from .dataset import _host
    from . import roads
    out = np.full((len(p), 3), 128, np.uint8)
    for c, cam in enumerate(env.camera_list):
        pic = lambda n: _host(obs[n][c][world] if isinstance(obs[n], list) else obs[n][world, c]); uv, ok = roads.project(cam, p); i = np.flatnonzero(ok)
        if not len(i): continue
        x, y = np.clip(uv[i, 0].astype(int), 0, cam["width"] - 1), np.clip(uv[i, 1].astype(int), 0, cam["height"] - 1); d = pic("depth")[y, x]; there = np.linalg.norm(roads.rays(cam)[y, x] * d[:, None], axis=1); far = np.linalg.norm(p[i] - [cam["x"], cam["y"], cam["z"]], axis=1); see = np.abs(there - far) < .3 + .02 * far; out[i[see]] = pic("rgb")[y[see], x[see]]
    return out
