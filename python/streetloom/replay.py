"""Recording drives and playing them back.

    env.record("drive.lsr"); ...; env.stop_recording()
    for obs in streetloom.Replay("drive.lsr", cameras="surround", device="cpu"): ...      # other cameras, LiDAR or weather than when it was recorded

A recording holds what the drive was made of: the settings, the seeds, every action and every order. Playing it back drives it again, which gives exactly
the same drive with the same version of the simulator; a check every 50 steps finds out if it does not. With record(poses=True) the places of everybody are
stored too, and Replay(..., poses=True) puts them there instead of driving.
"""
import gzip, hashlib, json, os, struct, zlib
import numpy as np
from . import Env

MAGIC = b"lightsim recording 1\n"; CHECK = 50; NOBODY = 0xFFFF
SEES = ("cameras", "width", "height", "antialias", "lidar", "radar", "voxels", "neural", "device", "shadows", "shadow_resolution", "sun_shadows", "ambient_occlusion", "indirect_light", "look", "view_distance", "lod_pixels", "pack", "validate", "vram_budget", "full_textures", "outputs", "auto_reset", "max_steps", "weather", "worn_paint", "quality", "passes")
def _digest(path): return hashlib.sha256(open(path, "rb").read()).hexdigest()

class Tape:
    def __init__(self, env, path, poses):
        made = {k: v for k, v in env._made.items() if k not in SEES}; made["map"] = os.path.abspath(made["map"]) if made["map"] else None
        self.env, self.poses, self.steps, self.kept = env, poses, 0, set(); self.f = gzip.open(path, "wb", 6); self.f.write(MAGIC + json.dumps(dict(made=made, poses=poses, map_sha256=_digest(made["map"]) if made["map"] else None)).encode() + b"\n")
    def note(self, kind, *a):
        w = self.f.write
        if kind == "R": w(b"R" + struct.pack("<IQi", *a))
        elif kind == "W": w(b"W" + struct.pack("<I", a[0]) + a[1].tobytes())
        elif kind == "G": w(b"G" + struct.pack("<If", *a))
        elif kind == "O": w(b"O" + struct.pack("<IIII", a[0], a[1], a[2], len(a[3])) + a[3].tobytes())
        elif kind == "K": w(b"K" + struct.pack("<II", *a)); self.kept.add(a[1])
        elif kind == "B":
            if a[0] not in self.kept: raise ValueError("this moment was saved before the recording began")
            w(b"B" + struct.pack("<II", *a))
        elif kind == "S":
            w(b"A" if a[0] is None else b"S" + a[0].tobytes()); self.steps += 1
            if self.steps % CHECK == 0: w(b"C" + struct.pack("<I", _crc(self.env)))
            if self.poses:
                for i in range(self.env.worlds): world = self.env.world(i); world._stale = True; w(b"P" + struct.pack("<Id", i, world.time) + _pack(world.actors)); world._stale = True
    def close(self): self.f.close()

def _crc(env): env._ok(env._lib.ls_state(env._h, env._ego.ctypes.data, env._route.ctypes.data, env._objects.ctypes.data, env._scratch.ctypes.data)); return zlib.crc32(env._objects.tobytes(), zlib.crc32(env._ego.tobytes()))
_ROW = np.dtype([("i", "<u2"), ("kind", "u1"), ("type", "u1"), ("lamps", "u1"), ("pad", "u1"), ("p", "<f4", 7), ("extra", "<f8")])
def _pack(a):
    k = np.flatnonzero(a[:, 0]); r = np.zeros(len(k), _ROW); r["i"] = k; r["kind"], r["type"], r["lamps"] = a[k, 0], a[k, 13], a[k, 14]; r["p"] = a[k][:, [2, 3, 4, 5, 6, 7, 8]]; r["extra"] = a[k, 19]; return struct.pack("<H", len(k)) + r.tobytes()

class Replay:
    """Iterate over it to get the observations, first those of the start. Keywords replace what the simulator sees with, not what happened: cameras, lidar, outputs, device, weather ...
    `env` is the simulator: its `steps`, `world(i)` and so on work as usual, but do not step it yourself."""
    def __init__(self, path, poses=False, images=True, **see):
        self.f = gzip.open(path, "rb")
        if self.f.readline() != MAGIC: raise ValueError(f"{path} is no recording of this version")
        head = json.loads(self.f.readline()); made = head["made"]; bad = [k for k in see if k not in SEES + ("map",)]; self.images, self.poses = images, poses
        if bad: raise ValueError(f"{bad[0]!r} is part of the drive and cannot be changed")
        if poses and not head["poses"]: raise ValueError("this recording has no poses; record with poses=True")
        self.weather = see.pop("weather", None); self.worn = see.get("worn_paint"); made.update(see)
        if made["map"] and _digest(made["map"]) != head["map_sha256"]: raise ValueError(f"{made['map']} is not the map this was recorded on")
        self.env = Env(**{**dict(cameras=None, device="cpu", auto_reset=False), **made}); self.worlds = self.env.worlds
        if self.weather: self.env._weather_ids(self.weather)
    def _read(self, fmt): n = struct.calcsize(fmt); b = self.f.read(n); return struct.unpack(fmt, b) if len(b) == n else (_ for _ in ()).throw(EOFError("the recording breaks off"))
    def __iter__(self):
        e = self.env; lib, h = e._lib, e._h; pending = False; steps = 0; kept = {}
        while True:
            t = self.f.read(1)
            if pending and t in (b"", b"A", b"S"): yield e._look(self.images); pending = False
            if t == b"": break
            if t == b"R":
                w, seed, weather = self._read("<IQi")
                if e._cuda: e._cuda.wait()
                e._ok(lib.ls_reset(h, w, seed, e._weather_ids(self.weather)[w] if self.weather else weather)); e.steps[w] = 0; pending = True
                if self.worn is not None: e._ok(lib.ls_worn(h, w, e._worn(seed)))
            elif t == b"G":
                w, v = self._read("<If"); pending = True
                if self.worn is None: e._ok(lib.ls_worn(h, w, v))
            elif t == b"W":
                (w,) = self._read("<I"); v = np.frombuffer(self.f.read(20), np.float32).copy()
                if not self.weather: e._ok(lib.ls_weather(h, w, v.ctypes.data))
                pending = True
            elif t == b"O":
                w, what, who, n = self._read("<IIII"); v = np.frombuffer(self.f.read(8 * n), np.float64).copy(); pending = True
                if not self.poses: e._ok(min(lib.ls_order(h, w, what, who, v.ctypes.data, n), 0))
            elif t == b"K": w, k = self._read("<II"); kept[k] = lib.ls_keep(h, w), e.steps[w]
            elif t == b"B":
                k, w = self._read("<II"); pending = True
                if e._cuda: e._cuda.wait()
                e._ok(lib.ls_put_back(h, kept[k][0], w)); e.steps[w] = kept[k][1]
            elif t in b"AS":
                a = None if t == b"A" else np.frombuffer(self.f.read(8 * e.worlds), np.float32).copy()
                if e._cuda: e._cuda.wait()
                e._ok(lib.ls_step(h, None if a is None or self.poses else a.ctypes.data)); e.steps += 1; steps += 1; pending = True
            elif t == b"C":
                (c,) = self._read("<I")
                if not self.poses and not self.weather and _crc(e) != c: raise RuntimeError(f"step {steps}: this version of the simulator drives differently from the one that recorded this; record with poses=True to be independent of the version")
            elif t == b"P": w, time = self._read("<Id"); (n,) = self._read("<H"); r = np.frombuffer(self.f.read(n * _ROW.itemsize), _ROW); self._pose(w, time, r) if self.poses else None
            else: raise ValueError("damaged recording")
    def _pose(self, w, time, rows):
        e = self.env; e.order(w, 12, 0, 3); e.order(w, 13, 0, time)
        for r in rows: x, y, z, yaw, slope, bank, v = map(float, r["p"]); e.order(w, 7, int(r["i"]), *((x, y, yaw, v, z, slope, bank, int(r["type"]), int(r["lamps"]), float(r["extra"])) if r["kind"] == 1 else (x, y, yaw, v, z, float(r["extra"]), int(r["type"]))))
    def close(self): self.f.close(); self.env.close()
    def __enter__(self): return self
    def __exit__(self, *a): self.close()
