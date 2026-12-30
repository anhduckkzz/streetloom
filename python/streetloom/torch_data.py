"""Datasets for PyTorch: from the files that `streetloom.Dataset` writes, or straight from the simulator without files.

    from torch.utils.data import DataLoader
    from streetloom.torch_data import Files, Live, collate

    train = DataLoader(Files("out", "train", ("boxes", "masks")), batch_size=4, shuffle=True, collate_fn=collate)      # what the detectors of torchvision take
    depth = DataLoader(Files("out", "train", "depth"), batch_size=8, shuffle=True)                                      # picture, metres
    fresh = DataLoader(Live(dict(worlds=4, cameras="front", scenario="all"), "semantic", frames=10000), batch_size=8)   # never the same picture twice

An item is (picture, target). The picture is (3, h, w) uint8. Asked for one of "semantic" and "depth", the target is that map alone, else a dict:
  boxes     boxes (n, 4) as x0, y0, x1, y1, labels (n) counted from 1 in the order of `classes`, area, iscrowd, image_id, track
  masks     masks (n, h, w)                                                      needs the format "maps"
  boxes3d   boxes3d (n, 7): centre x (right), y (down), z (forward) in metres from the camera, length, width, height, rotation_y as in KITTI; K (3, 3)
  semantic  semantic (h, w), class numbers of the simulator                      needs "maps"
  depth     depth (h, w) in metres, 0 where nothing is                           needs "maps"
"""
import json, math, os
import numpy as np, torch
from torch.utils.data import Dataset, IterableDataset, get_worker_info
from . import cameras as _cam
from .dataset import CLASSES, Dataset as _Writer, _host

TARGETS = ("boxes", "masks", "boxes3d", "semantic", "depth")
def _targets(t):
    t = (t,) if isinstance(t, str) else tuple(t); bad = [x for x in t if x not in TARGETS]
    if bad or not t: raise ValueError(f"unknown target {bad[0]!r}; choose from {TARGETS}" if bad else "no target given")
    return t
def _read(path):
    try: import cv2
    except ImportError: from PIL import Image; return np.array(Image.open(path))
    a = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None: raise OSError(f"could not read {path}")
    return a[..., ::-1].copy() if a.ndim == 3 else a
def _target(want, things, names, size, place, R, turn, K, number, ids, sem, depth):
    """`things`: dicts as in frames.jsonl."""
    if len(want) == 1 and want[0] in ("semantic", "depth"): return torch.from_numpy(np.array(sem if want[0] == "semantic" else depth).astype(np.int64 if want[0] == "semantic" else np.float32))
    things = [t for t in things if t["cls"] in names]; out = dict(image_id=torch.tensor(number)); kinds = {v: k for k, v in CLASSES.items()}
    if {"boxes", "masks", "boxes3d"} & set(want): b = torch.tensor([t["box"] for t in things], dtype=torch.float32).reshape(-1, 4); out.update(boxes=b, labels=torch.tensor([names.index(t["cls"]) + 1 for t in things], dtype=torch.int64), track=torch.tensor([t["id"] for t in things], dtype=torch.int64), area=(b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), iscrowd=torch.zeros(len(things), dtype=torch.int64))
    if "masks" in want: out["masks"] = torch.from_numpy(np.stack([(ids == t["id"]) & (sem == kinds[t["cls"]]) for t in things]).astype(np.uint8)) if things else torch.zeros((0, *size), dtype=torch.uint8)
    if "boxes3d" in want: out["boxes3d"] = torch.tensor([[*((np.array(t["center"]) - place) @ R), *t["size"], math.remainder(-(t["yaw"] - turn) - math.pi / 2, 2 * math.pi)] for t in things], dtype=torch.float32).reshape(-1, 7); out["K"] = torch.tensor(K, dtype=torch.float32)
    if "semantic" in want: out["semantic"] = torch.from_numpy(np.array(sem).astype(np.int64))
    if "depth" in want: out["depth"] = torch.from_numpy(np.array(depth).astype(np.float32))
    return out

class Files(Dataset):
    """Pictures and labels from a folder. `target`: one or several of TARGETS. `classes`: names, all of the dataset unless given; other objects are left out. `camera`: labels of the cameras to use.
    `where`: a function of a row of frames.jsonl. `transform`: called with (picture, target), returns both."""
    def __init__(self, folder, split="train", target="boxes", classes=None, camera=None, where=None, transform=None):
        self.folder, self.target, self.transform = folder, _targets(target), transform
        with open(os.path.join(folder, "dataset.json"), encoding="utf8") as f: about = json.load(f)
        self.classes = list(classes or about["classes"]); bad = [c for c in self.classes if c not in about["classes"]]; camera = (camera,) if isinstance(camera, str) else camera
        if bad: raise ValueError(f"unknown class {bad[0]!r}; the dataset has {about['classes']}")
        if {"masks", "semantic", "depth"} & set(self.target) and "maps" not in about["formats"]: raise ValueError('masks, semantic and depth need a dataset written with the format "maps"')
        with open(os.path.join(folder, "frames.jsonl"), encoding="utf8") as f: rows = [json.loads(l) for l in f]
        self.items = [c for r in rows if (split is None or r["split"] == split) and (where is None or where(r)) for c in r["cameras"] if camera is None or c["label"] in camera]
    def __len__(self): return len(self.items)
    def _map(self, kind, file): return _read(os.path.join(self.folder, *file.replace("images", kind, 1).rsplit(".", 1)[0].split("/")) + ".png")
    def __getitem__(self, i):
        c = self.items[i]; w = set(self.target); rgb = _read(os.path.join(self.folder, *c["file"].split("/"))); ids = sem = depth = None; R = np.array(c["rotation"])
        if "masks" in w: v = self._map("instance", c["file"]).astype(np.int64); ids = v[..., 0] + 256 * v[..., 1] + 65536 * v[..., 2]
        if w & {"masks", "semantic"}: sem = self._map("semantic", c["file"])
        if "depth" in w: depth = self._map("depth", c["file"]) / 256.
        p = torch.from_numpy(rgb).permute(2, 0, 1), _target(self.target, c["objects"], self.classes, rgb.shape[:2], np.array(c["place"]), R, math.atan2(R[1, 2], R[0, 2]), c["K"], i, ids, sem, depth)
        return self.transform(*p) if self.transform else p

class Live(IterableDataset):
    """Pictures and labels made while you train. `settings`: a dict for `streetloom.make`; `outputs` and `device` are chosen here. `every`: steps between two pictures. `frames`: how many items, endless unless given.
    `restart`: seconds after which the worlds start anew elsewhere. The simulator opens in the process that reads: with workers, each opens one, with its own seed, so mind the memory of the GPU."""
    def __init__(self, settings=None, target="boxes", every=10, frames=None, seed=0, classes=None, restart=30., min_pixels=30, max_distance=150., transform=None):
        self.settings, self.target, self.every, self.frames, self.seed, self.restart, self.least, self.far, self.transform = dict(settings or {}), _targets(target), int(every), frames, int(seed), restart, min_pixels, max_distance, transform; self.classes = list(classes or CLASSES.values()); bad = [c for c in self.classes if c not in CLASSES.values()]
        if bad: raise ValueError(f"unknown class {bad[0]!r}; choose from {tuple(CLASSES.values())}")
        if self.settings.pop("outputs", None): raise ValueError("Live chooses `outputs` itself, from `target`")
    def __len__(self):
        if self.frames is None: raise TypeError("this dataset has no end; give `frames`")
        return self.frames
    def __iter__(self):
        from types import SimpleNamespace
        from . import make
        like = SimpleNamespace(min_pixels=self.least, classes=CLASSES)
        me = get_worker_info(); part, parts = (me.id, me.num_workers) if me else (0, 1); left = None if self.frames is None else len(range(part, self.frames, parts)); want = set(self.target); outputs = {"rgb"} | ({"boxes"} if want & {"boxes", "masks", "boxes3d"} else set()) | ({"instance", "semantic"} if want & {"boxes", "masks", "boxes3d"} else set()) | (want & {"semantic", "depth"}); n = part
        k = dict(weather="random", cameras="front"); k.update(self.settings); k["device"] = "cpu"; dt = k.get("dt", .05); k.setdefault("max_steps", max(self.every, int(self.restart / dt)))
        if left == 0: return
        with make(outputs=tuple(sorted(outputs)), **k) as env:
            R = [_cam.axes(c).T for c in env.camera_list]; env.reset(seed=self.seed + part * 1_000_003)
            while True:
                for i in range(self.every): obs = env.step(images=i == self.every - 1)[0]
                for w in range(env.worlds):
                    world = env.world(w); world._stale = True
                    for c, cam in enumerate(env.camera_list):
                        pic = lambda name: _host(obs[name][c][w] if isinstance(obs[name], list) else obs[name][w, c]) if name in obs else None
                        things = []; ids, sem = pic("instance"), pic("semantic")
                        for b in pic("boxes") if "boxes" in obs else ():
                            if int(b[1]) not in CLASSES or b[6] < self.least or b[19] > self.far: continue
                            things.append(dict(id=int(b[0]), cls=CLASSES[int(b[1])], box=b[2:6].tolist(), pixels=int(b[6]), center=b[11:14].tolist(), size=b[14:17].tolist(), yaw=float(b[17])))
                            if int(b[1]) in (18, 19): _Writer._more(like, things, world.actors, int(b[0]) - env.first_actor, 19, ids, sem)      # bicycle and rider apart, as in files
                        K = [[cam["focal"][0], 0, cam["center"][0]], [0, cam["focal"][1], cam["center"][1]], [0, 0, 1]]; rgb = np.array(pic("rgb")); p = torch.from_numpy(rgb).permute(2, 0, 1), _target(self.target, things, self.classes, rgb.shape[:2], np.array([cam["x"], cam["y"], cam["z"]]), R[c], math.radians(cam["yaw"]), K, n, ids, sem, pic("depth")); n += parts
                        yield self.transform(*p) if self.transform else p
                        if left is not None:
                            left -= 1
                            if left == 0: return

def collate(batch):
    """For targets that are dicts: a list of pictures in [0, 1] and a list of targets, as the detectors of torchvision take them."""
    return [p.float() / 255 if p.dtype == torch.uint8 else p for p, _ in batch], [t for _, t in batch]
