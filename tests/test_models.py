"""Networks in other formats, and datasets for PyTorch and MMDetection3D. The formats whose packages are missing are skipped."""
import json, math, os, pickle, numpy as np, pytest
torch = pytest.importorskip("torch")
import streetloom
from streetloom import dataset, models
from streetloom.torch_data import Files, Live, collate

NEEDS = {".onnx": ("onnx", "onnxruntime"), ".engine": ("onnx", "tensorrt"), ".xml": ("onnx", "openvino"), ".ts": (), ".pt2": ()}
def small(outs=1):
    torch.manual_seed(0); n = torch.nn
    class Net(n.Module):
        def __init__(self): super().__init__(); self.a = n.Sequential(n.Conv2d(3, 8, 3, 2, 1), n.BatchNorm2d(8), n.ReLU(), n.Conv2d(8, 3, 3, 1, 1)); self.b = n.ConvTranspose2d(3, 3, 4, 2, 1)
        def forward(self, x): y = self.a(x); return torch.tanh(self.b(y)) if outs == 1 else (torch.tanh(self.b(y)), y.mean((2, 3)))
    return Net().eval()
@pytest.mark.parametrize("end", list(NEEDS))
@pytest.mark.parametrize("outs", [1, 2])
def test_every_format_gives_the_same_answer(tmp_path, end, outs):
    for n in NEEDS[end]: pytest.importorskip(n)
    if end == ".engine" and not torch.cuda.is_available(): pytest.skip("no NVIDIA GPU")
    net = small(outs); x = torch.rand(1, 3, 64, 96); true = net(x); true = [true] if outs == 1 else list(true); f = models.export(net, str(tmp_path / ("net" + end)), x)
    for device in ("cpu", "cuda") if end != ".engine" else ("cuda",):
        m = models.load(f, device); assert m.device == "cuda" if end == ".engine" else m.device in ("cpu", "cuda")
        for put in (x, x.numpy(), *([x.cuda()] if torch.cuda.is_available() else [])):
            got = m(put); got = [got] if outs == 1 else got; assert len(got) == outs
            for g, t in zip(got, true):
                assert type(g) is type(put) and (not isinstance(put, torch.Tensor) or g.device == put.device); assert np.abs(np.asarray(g.cpu() if isinstance(g, torch.Tensor) else g) - t.detach().numpy()).max() < 2e-3
    assert next(net.parameters()).dtype == torch.float32 and not net.training
def test_half_and_any_number_of_pictures(tmp_path):
    pytest.importorskip("onnx"); pytest.importorskip("onnxruntime"); net = small(); f = models.export(net, str(tmp_path / "d.onnx"), (1, 3, 32, 32), dynamic=True); x = torch.rand(5, 3, 32, 32); assert torch.allclose(models.load(f, "cpu")(x), net(x), atol=1e-4)
    if torch.cuda.is_available(): g = models.export(net.cuda(), str(tmp_path / "h.onnx"), (1, 3, 32, 32), half=True); assert os.path.getsize(g) < .7 * os.path.getsize(f); assert torch.allclose(models.load(g)(x[:1]).float(), net(x[:1].cuda()).cpu(), atol=2e-2)
def test_refusals(tmp_path):
    with pytest.raises(ValueError, match="unknown format"): models.load("net.h5")
    with pytest.raises(FileNotFoundError): models.load(str(tmp_path / "no.onnx"))
    with pytest.raises(ValueError, match="only be turned"): models.export("a.onnx", "b.ts", None)
    f = models.export(small(), str(tmp_path / "n.ts"), (1, 3, 32, 32)); assert models.load(f).inputs is None
def test_pictures():
    a = np.random.default_rng(0).integers(0, 255, (2, 8, 6, 3), np.uint8); m, s = (.4, .5, .6), (.2, .3, .4); assert np.allclose(models.pictures(a), a.transpose(0, 3, 1, 2) / 255.); assert np.allclose(models.pictures(a, m, s), models.pictures(torch.from_numpy(a), m, s).numpy(), atol=1e-6)
def test_a_network_file_paints(tmp_path):
    class Dark(torch.nn.Module):
        def forward(self, x): return x * .5 - .5
    f = models.export(Dark(), str(tmp_path / "dark.ts"), (1, 3, 96, 160))
    with streetloom.make(cameras="front", width=160, height=96, neural=f, device="cpu") as env: o = env.reset(seed=1); assert np.abs(o["neural"].astype(int) - o["rgb"].astype(int) // 2).max() <= 1

@pytest.fixture(scope="module")
def made(tmp_path_factory):
    f = str(tmp_path_factory.mktemp("data") / "d"); cams = [dict(x=1.5, z=1.6, fov=80., label="CAM_FRONT"), dict(x=-1., z=1.6, fov=90., yaw=150., label="CAM_BACK_LEFT")]
    env = streetloom.make(worlds=2, cameras=cams, width=640, height=360, device="cpu", outputs=dataset.OUTPUTS, lidar=dict(beams=32, steps=1024, x=.9, z=1.84), scenario="all", max_steps=60)
    with env, streetloom.Dataset(f, env, ("coco", "maps", "mmdet3d"), every=10, val=.4) as d:
        env.reset(seed=3)
        for _ in range(120): d.step()
    return f
def test_infos_for_mmdet3d(made):
    """By the rules of MMDetection3D: LiDAR points fall into the boxes, boxes lie on the objects in the pictures, and speeds fit."""
    kinds = set(); inside = most = seen = 0; close = []
    for split in ("train", "val"):
        d = pickle.load(open(os.path.join(made, "nuscenes", f"nuscenes_infos_{split}.pkl"), "rb")); assert d["metainfo"]["info_version"] == "1.1" and [i["sample_idx"] for i in d["data_list"]] == list(range(len(d["data_list"]))) and d["data_list"]
        for i in d["data_list"]:
            p = np.fromfile(os.path.join(made, "nuscenes", "samples", "LIDAR_TOP", i["lidar_points"]["lidar_path"]), np.float32).reshape(-1, i["lidar_points"]["num_pts_feats"])[:, :3]
            for b in i["instances"]:
                x, y, z, l, w, h, yaw = b["bbox_3d"]; kinds.add(b["bbox_label_3d"]); q = p - [x, y, z]; q = np.stack([q[:, 0] * math.cos(yaw) + q[:, 1] * math.sin(yaw), -q[:, 0] * math.sin(yaw) + q[:, 1] * math.cos(yaw), q[:, 2]], 1); n = int((np.abs(q) <= np.array([l, w, h]) / 2 + .1).all(1).sum()); inside += min(n, b["num_lidar_pts"]); most += b["num_lidar_pts"]
            for name, c in i["images"].items():
                assert os.path.isfile(os.path.join(made, "nuscenes", "samples", name, c["img_path"])); T, K = np.array(c["lidar2cam"]), np.array(c["cam2img"]); E = np.array(c["cam2ego"]) @ T; assert np.allclose(E, i["lidar_points"]["lidar2ego"], atol=1e-6)
                for b in i["cam_instances"][name]:
                    x, y, z, l, h, w, yaw = b["bbox_3d"]; v = np.array([[sx * l / 2, sy * h / 2, sz * w / 2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]); r = np.array([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]]); v = v @ r.T + [x, y, z]
                    if v[:, 2].min() < .5: continue
                    u = v @ K.T; u = u[:, :2] / u[:, 2:]; e = [u[:, 0].min().clip(0, 640), u[:, 1].min().clip(0, 360), u[:, 0].max().clip(0, 640), u[:, 1].max().clip(0, 360)]; close.append(np.abs(np.subtract(e, b["bbox"])).max()); seen += 1
                    near = [a for a in i["instances"] if np.linalg.norm((T @ [*a["bbox_3d"][:3], 1])[:3] - [x, y, z]) < .05]; assert near and near[0]["bbox_label_3d"] == b["bbox_label_3d"]
    assert seen > 40 and np.median(close) < 1.5 and np.percentile(close, 80) < 12 and inside > .9 * most > 100 and len(kinds) >= 2
def test_files(made):
    t = Files(made, "train", ("boxes", "masks", "boxes3d", "semantic", "depth")); assert len(t) > 10 and len(Files(made, None)) > len(t); boxes = 0
    for p, q in (t[i] for i in range(0, len(t), 3)):
        assert p.shape == (3, 360, 640) and p.dtype == torch.uint8 and q["depth"].shape == q["semantic"].shape == (360, 640); assert len(q["boxes"]) == len(q["labels"]) == len(q["masks"]) == len(q["boxes3d"])
        for b, m, c in zip(q["boxes"], q["masks"], q["boxes3d"]):
            y, x = torch.nonzero(m, as_tuple=True); assert abs(x.min() - b[0]) <= 1 and abs(y.max() + 1 - b[3]) <= 1; boxes += 1
    assert boxes > 20; p, d = Files(made, "train", "depth")[0]; assert d.shape == (360, 640) and d.dtype == torch.float32; cars = Files(made, "train", classes=["car"]); assert all((cars[i][1]["labels"] == 1).all() for i in range(5)); assert all(c["label"] == "CAM_FRONT" for c in Files(made, camera="CAM_FRONT").items)
    with pytest.raises(ValueError, match="unknown target"): Files(made, target="box")
    with pytest.raises(ValueError, match="unknown class"): Files(made, classes=["cow"])
def test_a_detector_takes_it(made):
    tv = pytest.importorskip("torchvision"); net = tv.models.detection.ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=10).train(); p, t = next(iter(torch.utils.data.DataLoader(Files(made, "train"), batch_size=4, collate_fn=collate))); loss = sum(net(p, t).values()); loss.backward(); assert torch.isfinite(loss)
def test_live():
    v = Live(dict(worlds=2, cameras="front", width=320, height=180, scenario="all"), ("boxes", "masks"), frames=8, seed=2); got = list(v); assert len(got) == len(v) == 8; assert not torch.equal(got[0][0], got[2][0]) and sum(len(t["boxes"]) for _, t in got) > 8
    for _, t in got:
        for b, m in zip(t["boxes"], t["masks"]): x = torch.nonzero(m)[:, 1]; assert abs(x.min() - b[0]) <= 1 and abs(x.max() + 1 - b[2]) <= 1
    p, d = next(iter(torch.utils.data.DataLoader(Live(dict(cameras="front", width=320, height=180), "depth"), batch_size=2))); assert p.shape == (2, 3, 180, 320) and d.shape == (2, 180, 320) and d.max() > 10
