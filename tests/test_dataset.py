"""Datasets: what is written must be readable by others' rules and agree with the pictures. Needs a GPU with mesh shaders."""
import json, os, numpy as np, pytest
import streetloom
from streetloom import dataset

LABELS = [dict(x=1.5, z=1.6, fov=80., label="CAM_FRONT"), dict(x=-1., z=1.6, fov=90., yaw=150., label="CAM_BACK_LEFT")]
@pytest.fixture(scope="module")
def made(tmp_path_factory):
    f = str(tmp_path_factory.mktemp("data") / "d"); kept = []
    formats = ["coco", "yolo", "kitti", "nuscenes", "vqa", "maps"] + (["video"] if any(__import__("importlib").util.find_spec(m) for m in ("av", "cv2")) else [])
    env = streetloom.make(worlds=2, cameras=LABELS, width=640, height=360, device="cpu", outputs=dataset.OUTPUTS, lidar=dict(beams=16, steps=512), weather="random", max_steps=40)
    with env, streetloom.Dataset(f, env, formats, every=10, val=.4, lanes=40, image="png") as d:
        env.reset(seed=3)
        for i in range(120):
            o = d.step()[0]
            if (i + 1) % 10 == 0: kept.append((np.array(o["rgb"]), np.array(o["instance"]), np.array(o["depth"]), np.array(o["semantic"])))
    return f, kept, formats
def load(*p):
    with open(os.path.join(*p), encoding="utf8") as h: return json.load(h) if p[-1].endswith("json") else [json.loads(l) for l in h]
def picture(*p): Image = pytest.importorskip("PIL.Image"); return np.array(Image.open(os.path.join(*p)))

def test_frames_and_scenes(made):
    f, kept, _ = made; rows = load(f, "frames.jsonl"); scenes = load(f, "scenes.jsonl"); assert len(rows) == 24 and sum(s["frames"] for s in scenes) == 24 and {r["split"] for r in rows} == {"train", "val"}
    for s in scenes: assert {r["split"] for r in rows if r["scene"] == s["name"]} <= {s["split"]} and s["weather"] in streetloom.WEATHER
    for i, r in enumerate(rows):
        for c, k in enumerate(r["cameras"]): assert np.array_equal(picture(f, *k["file"].split("/")), kept[i // 2][0][i % 2, c])
        assert r["lanes"] and os.path.getsize(os.path.join(f, r["lidar"][0]["file"])) % 20 == 0
    one = [r for r in rows if r["scene"] == scenes[0]["name"]]; a, b = (np.array(r["ego"]["place"]) for r in one[:2]); assert np.linalg.norm(b - a) < 15
def test_coco(made):
    f, kept, _ = made; rows = load(f, "frames.jsonl"); n = 0; C = pytest.importorskip("pycocotools.coco"); by = {k["file"].split("/")[-1]: (i, c) for i, r in enumerate(rows) for c, k in enumerate(r["cameras"])}
    for split in ("train", "val"):
        c = C.COCO(os.path.join(f, "annotations", f"instances_{split}.json")); assert len(c.cats) == 9
        for a in c.anns.values():
            q = c.imgs[a["image_id"]]; assert os.path.isfile(os.path.join(f, "images", split, q["file_name"])); i, k = by[q["file_name"]]; m = c.annToMask(a).astype(bool); assert np.array_equal(m, (kept[i // 2][1][i % 2, k] == a["track_id"]) & (kept[i // 2][3][i % 2, k] == {1: 7, 2: 8, 3: 12, 4: 13, 5: 14, 6: 15, 7: 16, 8: 19, 9: 18}[a["category_id"]])); assert m.sum() == a["area"]
            y, x = np.nonzero(m); assert np.allclose(a["bbox"], [x.min(), y.min(), x.max() + 1 - x.min(), y.max() + 1 - y.min()], atol=.11); n += 1
    assert n > 100
def test_yolo(made):
    f, _, _ = made; rows = load(f, "frames.jsonl"); text = open(os.path.join(f, "data.yaml")).read(); assert "  2: person" in text and "train: images/train" in text
    for r in rows:
        for k in r["cameras"]:
            v = np.loadtxt(os.path.join(f, k["file"].replace("images", "labels", 1)[:-4] + ".txt"), ndmin=2); assert len(v) == len(k["objects"])
            if len(v): assert (v[:, 1:] >= 0).all() and (v[:, 1:] <= 1).all(); b = np.array([t["box"] for t in k["objects"]]); assert np.abs((v[:, 1] - v[:, 3] / 2) * 640 - b[:, 0]).max() < .01 and np.abs((v[:, 2] + v[:, 4] / 2) * 360 - b[:, 3]).max() < .01
def test_kitti_boxes_lie_on_the_objects(made):
    """The 3D box, read by KITTI's own rules and projected with its calibration, must give the 2D box; LiDAR points must fall into the 3D boxes."""
    f, _, _ = made; base = os.path.join(f, "kitti", "training"); good = whole = inside = 0
    for n in sorted(os.listdir(os.path.join(base, "label_2"))):
        cal = {l.split(":")[0]: np.array(l.split(":")[1].split(), float) for l in open(os.path.join(base, "calib", n)) if ":" in l}; P = cal["P2"].reshape(3, 4); T = cal["Tr_velo_to_cam"].reshape(3, 4); p = np.fromfile(os.path.join(base, "velodyne", n[:-3] + "bin"), np.float32).reshape(-1, 4)[:, :3]; q = p @ T[:, :3].T + T[:, 3]
        for l in open(os.path.join(base, "label_2", n)):
            t = l.split(); assert len(t) == 15; cut, hidden, alpha, *b = map(float, t[1:8]); h, w, L, x, y, z, ry = map(float, t[8:])
            c, s = np.cos(ry), np.sin(ry); X = np.array([L, L, -L, -L] * 2) / 2; Y = np.array([0] * 4 + [-h] * 4); Z = np.array([w, -w, -w, w] * 2) / 2; pts = np.stack([c * X + s * Z + x, Y + y, -s * X + c * Z + z], 1)
            d = q - [x, y, z]; u, v = c * d[:, 0] - s * d[:, 2], s * d[:, 0] + c * d[:, 2]; inside += ((np.abs(u) < L / 2) & (np.abs(v) < w / 2) & (d[:, 1] < -.2) & (d[:, 1] > -h)).sum()
            if pts[:, 2].min() < .5 or cut > .01: continue
            i = pts @ P[:, :3].T; i = i[:, :2] / i[:, 2:]; whole += 1; good += np.abs(np.concatenate([i.min(0), i.max(0)]) - b).max() < 6
    assert whole > 80 and good / whole > .95 and inside > 5000
def test_nuscenes_links(made):
    f, _, _ = made; total = 0
    for split in ("train", "val"):
        T = {n: load(f, "nuscenes", f"v1.0-{split}", n + ".json") for n in ("category", "attribute", "visibility", "instance", "sensor", "calibrated_sensor", "ego_pose", "log", "scene", "sample", "sample_data", "sample_annotation", "map")}; I = {n: {r["token"]: r for r in v} for n, v in T.items()}
        for n, v in T.items(): assert len(I[n]) == len(v), n
        for d in T["sample_data"]:
            assert d["sample_token"] in I["sample"] and d["ego_pose_token"] in I["ego_pose"] and os.path.isfile(os.path.join(f, "nuscenes", d["filename"])); c = I["calibrated_sensor"][d["calibrated_sensor_token"]]; assert c["sensor_token"] in I["sensor"]
            for k in ("prev", "next"): assert d[k] == "" or I["sample_data"][d[k]][{"prev": "next", "next": "prev"}[k]] == d["token"]
        for a in T["sample_annotation"]:
            i = I["instance"][a["instance_token"]]; assert i["category_token"] in I["category"] and a["visibility_token"] in I["visibility"] and all(t in I["attribute"] for t in a["attribute_tokens"]) and abs(np.linalg.norm(a["rotation"]) - 1) < 1e-6; total += a["num_lidar_pts"]
            if a["next"]: b = I["sample_annotation"][a["next"]]; assert b["prev"] == a["token"] and b["instance_token"] == a["instance_token"]
        for m in T["map"]: assert set(m["log_tokens"]) == set(I["log"])
        # What stands still in the world must stay in its place while the car moves.
        still = [a for a in T["sample_annotation"] if a["next"] and I["attribute"][a["attribute_tokens"][0]]["name"] == "vehicle.stopped" and I["attribute"][I["sample_annotation"][a["next"]]["attribute_tokens"][0]]["name"] == "vehicle.stopped"]; move = [np.linalg.norm(np.subtract(a["translation"], I["sample_annotation"][a["next"]]["translation"])) for a in still]; assert not move or np.percentile(move, 80) < .15
    assert total > 200
def test_questions(made):
    f, _, _ = made; n = 0; kinds = set(); rows = {r["frame"]: r for r in load(f, "frames.jsonl")}
    for split in ("train", "val"):
        for q in load(f, "vqa", split + ".jsonl"):
            a, b = q["conversations"]; assert a["from"] == "human" and a["value"].startswith("<image>\n") and b["from"] == "gpt" and b["value"] and os.path.isfile(os.path.join(f, q["image"])); n += 1; kinds.add(q["category"])
            if q["category"] == "counting" and "cars" in a["value"]: k = [t for t in rows[q["id"].rsplit("_", 1)[0]]["cameras"][0]["objects"] if t["cls"] == "car"]; assert (f" {len(k)} car" if k else " no cars") in b["value"]
    assert n > 60 and {"planning", "distance", "scene", "counting"} <= kinds
def test_planning_answers():
    cam = dict(width=1000, height=500, objects=[]); ego = dict(speed=10., speed_limit=13., light="none", stop_distance=100.); row = dict(weather="own", ego=ego, cameras=[cam]); plan = lambda: [a for k, _, a in dataset.ask(row, 0, np.random.default_rng(0), 99) if k == "planning"][0]; assert plan().startswith("Speed up")
    ego.update(light="red", stop_distance=20.); assert "red" in plan(); t = dict(id=1, cls="person", box=[1, 1, 50, 90], pixels=2000, visibility=1., center=[12., 0., .9], size=[.4, .5, 1.8], yaw=1.5, speed=1., distance=12.); cam["objects"].append(t); assert "person" in plan(); t.update(cls="car", center=[9., 0., .8], size=[4.6, 1.8, 1.5], yaw=0., speed=5.); assert "Slow down: the car" in plan()
def test_maps(made):
    f, kept, _ = made; r = load(f, "frames.jsonl")[0]; k = r["cameras"][0]["file"]; i = picture(f, *k.replace("images", "instance", 1).split("/")).astype(int); assert np.array_equal(i[..., 0] + 256 * i[..., 1] + 65536 * i[..., 2], kept[0][1][0, 0]); d = picture(f, *k.replace("images", "depth", 1).split("/")) / 256; z = kept[0][2][0, 0]; m = (z > 0) & (z < 255.99); assert np.abs(d - z)[m].max() < .003 and not d[~m].any()
def test_videos(made):
    f, _, formats = made; cv2 = pytest.importorskip("cv2")
    for s in load(f, "scenes.jsonl"):
        for l in ("CAM_FRONT", "CAM_BACK_LEFT"):
            v = cv2.VideoCapture(os.path.join(f, "videos", f"{s['name']}_{l}.mp4")); n = 0
            while v.read()[0]: n += 1
            assert n == s["frames"]
def test_find(made):
    f, _, _ = made; d = dataset.Frames(f); r = d.find("car", nearer=25, visibility=.3); assert 0 < len(r) and all(any(t["cls"] == "car" and t["distance"] <= 25 for c in q["cameras"] for t in c["objects"]) for q in r); sky = d.rows[0]["weather"]; assert len(d.find(weather=sky)) == sum(q["weather"] == sky for q in d.rows); assert not d.find("bus", at_least=50) and len(d.find(where=lambda q: q["world"] == 1)) == 12
    with pytest.raises(ValueError): d.find("dragon")
def test_outlines_and_refusals(tmp_path):
    pytest.importorskip("cv2"); env = streetloom.make(cameras=[dict(x=1.5, fov=80.)], width=640, height=360, device="cpu", outputs=("rgb", "semantic", "instance", "boxes"))
    with env:
        with streetloom.Dataset(str(tmp_path / "a"), env, "yolo_seg", every=5, val=0) as d: env.reset(seed=1); [d.step() for _ in range(20)]
        import cv2; good = n = 0
        for r in load(str(tmp_path / "a"), "frames.jsonl"):
            k = r["cameras"][0]
            for l in open(os.path.join(tmp_path, "a", k["file"].replace("images", "labels", 1)[:-4] + ".txt")): v = np.array(l.split(), float); p = v[1:].reshape(-1, 2) * [640, 360]; assert len(p) >= 3; n += 1; good += any(np.abs(np.concatenate([p.min(0), p.max(0)]) - t["box"]).max() < 4 for t in k["objects"])
        assert n > 10 and good / n > .9
        for bad in (dict(formats="pascal"), dict(formats=("yolo", "yolo_seg")), dict(formats="maps")):
            with pytest.raises(ValueError): streetloom.Dataset(str(tmp_path / "b"), env, **bad)
        with pytest.raises(FileExistsError): streetloom.Dataset(str(tmp_path / "a"), env, "yolo")
def test_rle_of_easy_masks():
    M = pytest.importorskip("pycocotools.mask"); r = np.random.default_rng(0)
    for p in (0., .01, .5, 1.):
        for _ in range(5): m = r.random((37, 53)) < p; m[:, :9] = 0; m[:, 40:] = 0; assert np.array_equal(M.decode(dataset.rle(m[:, 9:40], 9, 53)).astype(bool), m); assert np.array_equal(M.decode(dataset.rle(m)).astype(bool), m)
def test_children_bicycles_and_the_fallen(tmp_path):
    """Riders are objects of their own, and who lies on the ground, or is a child, is marked as such."""
    def story(w, rng):
        w.clear(); w.ego.set_speed(0); a, b = w.person(w.point(9, 2), who="child"), w.person(w.point(10, .6), who="adult"); b.fall(); c = w.car(ahead=14, kind="cyclist", max_speed=0.); c.put(*w.point(13, 4.5), w.ego.yaw + 1.2); d = w.car(ahead=20, kind="cyclist_woman", max_speed=0.); d.put(*w.point(14, 0), w.ego.yaw + 1.2); d.fall()
    f = str(tmp_path / "x"); env = streetloom.make(width=640, height=360, cameras="front", vehicles=6, pedestrians=8, scenario=story, outputs=dataset.OUTPUTS, device="cpu", auto_reset=False)
    with streetloom.Dataset(f, env, formats=("coco", "kitti", "nuscenes", "yolo", "vqa"), every=20, val=0) as d:
        for _ in range(60): d.step(np.array([[-1., 0.]]))
    env.close(); t = load(f, "frames.jsonl")[-1]["cameras"][0]["objects"]; people = [q for q in t if q["cls"] == "person"]; bikes = [q for q in t if q["cls"] == "bicycle"]; man = [q for q in t if q["cls"] == "rider"]
    assert len(people) == 3 and sorted(q["lying"] for q in people) == [False, True, True] and [q["age"] for q in people if not q["lying"]] == ["child"] and all(q["size"][2] < .9 for q in people if q["lying"])
    assert len(bikes) == 2 and sorted(q["ridden"] for q in bikes) == [False, True] and len(man) == 1 and man[0]["id"] == next(q["id"] for q in bikes if q["ridden"]) and man[0]["box"][1] < next(q["box"][1] for q in bikes if q["ridden"])
    names = {c["token"]: c["name"] for c in load(f, "nuscenes", "v1.0-mini", "category.json")} if os.path.isdir(os.path.join(f, "nuscenes", "v1.0-mini")) else None
    labels = " ".join(open(os.path.join(f, "kitti", "training", "label_2", n)).read() for n in os.listdir(os.path.join(f, "kitti", "training", "label_2"))); assert "Cyclist" in labels and "Pedestrian" in labels
    assert "vehicle.bicycle" in str(names) or names is None

def test_hard_cases_show_what_they_say(tmp_path):
    """Crowds are found in the city of one's own accord, and who is called lying does not stand upright: a fall takes a moment."""
    import json
    K = dict(width=480, height=270); assert streetloom.hard.generate(tmp_path / "crowd", "crowd", frames=2, seed=5, **K) == 2
    assert streetloom.hard.generate(tmp_path / "lying", "lying", frames=6, seed=5, apart=.2, **K) == 6; n = 0
    for l in open(tmp_path / "lying" / "frames.jsonl"):
        for t in (t for c in json.loads(l)["cameras"] for t in c["objects"] if t.get("lying")): n += 1; assert t["size"][2] < 1.2 and t["size"][2] < max(t["size"][:2])
    assert n >= 6
