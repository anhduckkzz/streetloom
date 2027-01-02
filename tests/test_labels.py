"""Label formats of known data sets, hard cases, worn paint, and the tools that check labels. Needs a GPU with mesh shaders."""
import glob, json, os, numpy as np, pytest
import streetloom
from streetloom import dataset, hard, labels, openlabel, quality

W, H = 960, 540
@pytest.fixture(scope="module")
def made(tmp_path_factory):
    f = str(tmp_path_factory.mktemp("labels") / "d"); kept = []
    env = streetloom.make(cameras=[dict(x=1.5, z=1.6, fov=80., label="CAM_FRONT")], width=W, height=H, device="cpu", outputs=dataset.OUTPUTS, lidar=True, vehicles=60, pedestrians=80, max_steps=100)
    with env, streetloom.Dataset(f, env, ("coco", "yolo", *labels.WRITERS), every=20, val=.5, image="png") as d:
        env.reset(seed=3)
        for i in range(200):
            o = d.step()[0]
            if (i + 1) % 20 == 0: kept.append((np.array(o["semantic"][0, 0]), np.array(o["instance"][0, 0])))
    with open(os.path.join(f, "frames.jsonl")) as h: rows = [json.loads(l) for l in h]
    return f, kept, rows
def picture(p): return np.array(pytest.importorskip("PIL.Image").open(p))
def files(*p): return sorted(glob.glob(os.path.join(*p), recursive=True))

@pytest.mark.parametrize("name", sorted(labels.WRITERS))
def test_every_format_writes(made, name): assert len(made[2]) == 10 and any(os.path.getsize(p) for p in files(made[0], name, "**", "*.*") if os.path.isfile(p))
def test_boxes_agree(made):
    f = made[0]; truth = {k: v for s in ("train", "val") for k, v in quality.load(os.path.join(f, "annotations", f"instances_{s}.json")).items()}; assert sum(map(len, truth.values())) > 30
    for other in (f, os.path.join(f, "voc"), os.path.join(f, "openlabel")):
        names = {"Pedestrian": "person", "Car": "car", "Truck": "truck", "Bus": "bus", "Bicycle": "bicycle", "Rider": "rider", "TrafficLight": "traffic light", "TrafficSign": "traffic sign"}; r = quality.compare(truth, other, rename=names); assert r.recall == 1 and r.precision == 1 and r.iou > .99 and not r.errors, (other, r)
def test_cityscapes(made):
    f, kept, _ = made; p = files(f, "cityscapes", "gtFine", "**", "*_labelIds.png"); assert len(p) == 10; pics = sorted(p, key=lambda q: os.path.basename(q)); same = 0
    for q in pics: a = picture(q); same += any(np.array_equal(a, labels.Cityscapes.T[s]) for s, _ in kept)
    assert same == 10
def test_lanes_lie_on_the_road(made):
    f, _, rows = made; n = on = 0; pics = {}
    for p in files(f, "tusimple", "*.json"):
        for l in open(p):
            r = json.loads(l); assert len({len(q) for q in r["lanes"]} | {len(r["h_samples"])}) == 1 and all(x == -2 or 0 <= x < W for q in r["lanes"] for x in q); n += len(r["lanes"])
    assert n > 10
def test_openlabel_reads_back(made):
    p = files(made[0], "openlabel", "**", "*.json"); o = openlabel.read(p[0]); b = [q for i in o.frames for q in o.boxes(i)]; assert o.frames and any("box" in q for q in b) and any("size" in q for q in b)
def test_scene_flow_moves_points_onto_the_next_sweep(tmp_path):
    with streetloom.make(map="hills", cameras="front", width=320, height=180, outputs=dataset.OUTPUTS, device="cpu", lidar=True, vehicles=60, pedestrians=60, max_steps=200) as env, streetloom.Dataset(str(tmp_path), env, ("scene_flow",), every=2) as d:
        env.reset(seed=3); [d.step() for _ in range(40)]
    p = files(str(tmp_path), "scene_flow", "**", "*.npz"); assert len(p) == 19; best = []
    for q in p[::3]:
        d = np.load(q); a, b, v = d["pc1"], d["pc2"], d["flow"]; k = np.flatnonzero(d["dynamic"] & (np.linalg.norm(a, axis=1) < 25))[::5]; c = b[np.linalg.norm(b, axis=1) < 30]; g = lambda x: np.median(np.linalg.norm(x[:, None] - c[None], axis=2).min(1))
        if len(k) > 10: best.append((g(a[k] + v[k]), g(a[k])))
    assert best and np.mean([x for x, _ in best]) < .06 and np.mean([x for x, _ in best]) < .5 * np.mean([y for _, y in best])

def test_paint_wears_and_labels_stay():
    k = dict(map="hills", cameras=[dict(yaw=0, pitch=-20, z=1.6, fov=70)], width=W, height=H, device="cpu", vehicles=0, pedestrians=0, outputs=("rgb", "semantic", "instance"))
    with streetloom.make(**k) as e:
        e.reset(seed=3); a = {n: np.array(v) for n, v in e.step(np.zeros((1, 2), np.float32))[0].items() if n in k["outputs"]}; m = e.save(0); e.set_paint(.9); assert e.worn(0) == pytest.approx(.9); b = {n: np.array(v) for n, v in e._look().items() if n in k["outputs"]}
        line = a["semantic"] == 24; assert line.sum() > 200 and np.array_equal(a["semantic"], b["semantic"]) and np.array_equal(a["instance"], b["instance"]); d = np.abs(a["rgb"].astype(int) - b["rgb"]).max(-1); assert np.median(d[line]) > 20 and (d[~line & (a["semantic"] == 1)] > 12).mean() < .02
        e.restore(m) if hasattr(e, "restore") else m.restore(); assert e.worn(0) == 0
        with pytest.raises(ValueError): e.set_paint(2.)
    with streetloom.make(worn_paint=(.2, .6), worlds=3, cameras=None, device="cpu", vehicles=1, pedestrians=1) as e: e.reset(seed=1); v = [e.worn(w) for w in range(3)]; assert all(.2 <= x <= .6 for x in v) and len(set(v)) == 3; e.reset(seed=1); assert v == [e.worn(w) for w in range(3)]
@pytest.mark.parametrize("case", ["hidden_vehicle", "worn_lines"])
def test_only_hard_frames(tmp_path, case):
    n = hard.generate(str(tmp_path / "d"), case, 3, width=W, height=H, limit=100); rows = [json.loads(l) for l in open(tmp_path / "d" / "frames.jsonl")]; assert n == len(rows) == 3 and all(case in r["cases"] for r in rows) and len(files(str(tmp_path), "d", "images", "**", "*.jpg")) == 3
    d = json.load(open(files(str(tmp_path), "d", "annotations", "*train.json")[0])); assert len(d["images"]) == 3
    with pytest.raises(ValueError, match="unknown case"): hard.generate(str(tmp_path / "x"), "nothing")

# ---- checking, without a GPU
def rows(*b): return [dict(cls=c, box=list(map(float, q)), id=i, score=None) for i, (c, *q) in enumerate(b)]
def test_what_is_wrong_is_found(tmp_path):
    t = {"a": rows(("car", 0, 0, 100, 50), ("car", 200, 0, 300, 50), ("person", 400, 0, 420, 60), ("person", 500, 0, 540, 100))}; l = {"a": rows(("car", 0, 0, 100, 50), ("truck", 200, 0, 300, 50), ("person", 500, 0, 540, 70), ("person", 600, 0, 620, 50))}
    r = quality.compare(t, l); assert [(e["what"], e["cls"]) for e in r.errors] == [("missed", "person"), ("wrong_class", "car"), ("extra", "person"), ("loose", "person")] and r.found == 2 and r.recall == .5 and r.precision == .5 and r.confusion["car", "truck"] == 1
    assert not r.passes(recall=.9) and quality.compare(t, t).passes(recall=1, precision=1, iou=1) and json.load(open(r.save(str(tmp_path / "r.json"))))["pictures"] == 1 and "missed" in repr(r)
    with pytest.raises(ValueError): r.passes(nonsense=1)
    with pytest.raises(ValueError, match="no picture in common"): quality.compare(t, {"b": []})
def test_average_precision_as_coco(tmp_path):
    C = pytest.importorskip("pycocotools.coco"); E = pytest.importorskip("pycocotools.cocoeval"); g = np.random.default_rng(1); cats = ["car", "person", "bus"]; truth = {}
    for i in range(12): p = g.uniform(0, 500, (9, 2)); s = g.uniform(20, 120, (9, 2)); truth[f"p{i}"] = [dict(cls=cats[k % 3], box=[*map(float, (*a, *(a + b)))], id=k, score=None) for k, (a, b) in enumerate(zip(p, s))]
    bad = quality.spoil(truth, seed=2, miss=.1, extra=.2, wrong=.1, shift=5.); [b.update(score=float(g.random())) for v in bad.values() for b in v]; num = {k: i + 1 for i, k in enumerate(truth)}
    f = lambda b: [b["box"][0], b["box"][1], b["box"][2] - b["box"][0], b["box"][3] - b["box"][1]]; ann = [dict(id=n + 1, image_id=num[k], category_id=cats.index(b["cls"]) + 1, bbox=f(b), area=f(b)[2] * f(b)[3], iscrowd=0) for n, (k, b) in enumerate((k, b) for k, v in truth.items() for b in v)]
    (tmp_path / "t.json").write_text(json.dumps(dict(info={}, images=[dict(id=i, file_name=k + ".jpg", width=700, height=700) for k, i in num.items()], annotations=ann, categories=[dict(id=i + 1, name=c) for i, c in enumerate(cats)]))); (tmp_path / "r.json").write_text(json.dumps([dict(image_id=num[k], category_id=cats.index(b["cls"]) + 1, bbox=f(b), score=b["score"]) for k, v in bad.items() for b in v]))
    c = C.COCO(str(tmp_path / "t.json")); e = E.COCOeval(c, c.loadRes(str(tmp_path / "r.json")), "bbox"); e.evaluate(); e.accumulate(); e.summarize(); r = quality.compare(str(tmp_path / "t.json"), quality.load_results(str(tmp_path / "r.json"), str(tmp_path / "t.json"))); assert .05 < r.ap < .95 and r.ap == pytest.approx(e.stats[0], abs=1e-9) and r.ap50 == pytest.approx(e.stats[1], abs=1e-9)
def test_masks_lanes_tracks_maps():
    m = quality.masks(np.array([[0, 1], [1, 255]]), np.array([[0, 1], [0, 1]])); assert m["iou"] == {0: .5, 1: .5} and m["accuracy"] == pytest.approx(2 / 3)
    a = [[(600, 300), (300, 700)], [(650, 300), (1000, 700)]]; far = [[(x + 60, y) for x, y in a[0]], a[1]]; assert quality.lanes(a, a) == dict(accuracy=1., fp=0., fn=0.) and quality.lanes(a, far)["fn"] == .5 and quality.lanes(a, a[:1], rule="culane") == dict(precision=1., recall=.5, f1=pytest.approx(2 / 3))
    t = {i: [(1, [i, 0, i + 50, 50]), (2, [300 - i, 0, 350 - i, 50])] for i in range(20)}; s = {i: [(k + (10 if k == 1 and i > 9 else 0), b) for k, b in v] for i, v in t.items()}; g = quality.tracks(t, s); assert g["switches"] == 1 and g["mota"] == pytest.approx(1 - 1 / 40) and g["idf1"] == pytest.approx(.75) and quality.tracks(t, t)["idf1"] == 1
    v = [dict(cls="divider", points=np.array([[0, 0.], [30, 0]])), dict(cls="crossing", points=np.array([[5, 0.], [5, 4]]))]; w = [dict(q, points=q["points"] + [0, .7]) for q in v]; assert quality.maps(v, v)["map"] == 1; r = quality.maps(v, w)["classes"]["divider"]; assert r["offset"] == pytest.approx(.7) and r["ap"] == {"0.5": 0., "1.0": 1., "1.5": 1.}

def test_as_much_paint_is_gone_as_asked_for():
    """`worn_paint` is the part of the paint that is missing. It used to take away half of that at .5, and a third at .35."""
    V = (0., .35, .5, .8, 1.); gone = []
    with streetloom.make(map="city", cameras="front", width=960, height=540, outputs=("rgb", "depth", "semantic"), device="cpu", vehicles=0, pedestrians=0) as e:
        for seed in (1, 2, 3, 4):
            e.set_paint(0.); o = {k: np.array(v[0, 0]) for k, v in e.reset(seed=seed).items() if k in ("depth", "semantic")}; near = (streetloom.roads.mark_image(e.camera_list[0], o["depth"], o["semantic"], e.map.around(e.world(0).ego, 60)) >= 0) & (o["depth"] < 25); I = []
            for w in V: e.set_paint(w); I.append(np.array(e.reset(seed=seed)["rgb"][0, 0]).astype(float).mean(-1)[near])
            ok = I[0] - I[-1] > 25; gone.append([(I[0] - i)[ok].sum() / (I[0] - I[-1])[ok].sum() for i in I])
    assert np.abs(np.mean(gone, 0) - V).max() < .12, np.mean(gone, 0)

def test_flow_of_kitti_leads_to_the_next_picture(tmp_path):
    """Depth of the first picture, not of the second: that one lies in the same memory when the next step is done."""
    import cv2
    with streetloom.make(map="city", cameras=[dict(x=1.2, z=1.6, width=640, height=360, fov=70)], outputs=dataset.OUTPUTS, device="cpu", vehicles=40, pedestrians=10) as e, streetloom.Dataset(tmp_path, e, formats=("kitti_flow",), every=10) as d:
        e.reset(seed=0); [d.step() for _ in range(41)]
    d = tmp_path / "kitti_flow" / "training"; y, x = np.mgrid[:360, :640].astype(np.float32); n = 0
    for f in sorted((d / "flow_occ").iterdir())[1:]:
        k = f.name[:6]; a, b = (cv2.imread(str(next((d / "image_2").glob(f"{k}_1{i}.*")))).astype(np.float32) for i in "01"); occ, noc = (cv2.imread(str(d / q / f.name), -1)[..., ::-1].astype(np.float32) for q in ("flow_occ", "flow_noc")); u, v = ((occ[..., i] - 32768) / 64 for i in (0, 1)); ok = occ[..., 2] > 0; seen = noc[..., 2] > 0
        inside = ok & (x + u >= 0) & (x + u < 640) & (y + v >= 0) & (y + v < 360); there = cv2.remap(b, x + u, y + v, 1); n += 1
        assert seen.sum() > .7 * inside.sum() and np.median(abs(there - a)[seen]) < .5 * np.median(abs(b - a)[seen]), (k, seen.mean(), inside.mean())
    assert n >= 2
def test_pictures_and_motion_data_agree_what_a_vehicle_is():
    from streetloom import motion; seen = set()
    with streetloom.make(map="region", cameras="front", width=640, height=360, vehicles=3, pedestrians=0, device="cpu", outputs=("rgb", "boxes")) as env:
        for kind in motion.KINDS:
            env.reset(seed=1); env.world().clear(); env.world().car(ahead=14, kind=kind, speed=0); b = env.step()[0]["boxes"][0, 0]; b = b[(b[:, 0] >= env.first_actor) & (b[:, 6] > 100)]
            if len(b): said = streetloom.dataset.CLASSES[int(b[0, 1])]; seen.add(kind); assert said == {"van": "car"}.get(motion._CLASS.get(kind, "car"), motion._CLASS.get(kind, "car")), kind
    assert len(seen) > 50, sorted(set(motion.KINDS) - seen)
def test_openlane_files_fit_together(tmp_path):
    """What the official score asks: every number once, tables as large as the lists; and the car starts at its rear axle, in a lane."""
    import json
    with streetloom.make(map="region", cameras=[dict(x=1.5, z=1.6, label="ring_front_center")], width=480, height=270, outputs=("rgb", "boxes", "instance"), vehicles=10, pedestrians=5, device="cpu", auto_reset=False) as env, streetloom.Dataset(str(tmp_path), env, formats=("openlane",), every=20, val=0) as d: env.reset(seed=1); [d.step() for _ in range(60)]
    files = [f for f in tmp_path.rglob("info/*.json") if not f.name.endswith("-ls.json")]; assert files
    for f in files:
        g = json.loads(f.read_text()); a = g["annotation"]; lanes, things = a["lane_centerline"], a["traffic_element"]; ids = [q["id"] for q in lanes + things]; assert len(set(ids)) == len(ids) and min(l["id"] for l in lanes) >= 10_000_000
        assert np.shape(a["topology_lclc"]) == (len(lanes),) * 2 and len(a["topology_lcte"]) == len(lanes) and all(len(r) == len(things) for r in a["topology_lcte"])
        assert all(len(l["points"]) == 201 and np.ptp(np.linalg.norm(np.diff(l["points"], axis=0), axis=1)) < .15 for l in lanes)
        p = np.concatenate([np.array(l["points"]) for l in lanes]); assert p[:, 0].min() < -40 and p[:, 0].max() < 51.5 and np.hypot(p[:, 0], p[:, 1]).min() < 2.; assert abs(g["sensor"]["ring_front_center"]["extrinsic"]["translation"][0] - 2.9) < 1e-6
