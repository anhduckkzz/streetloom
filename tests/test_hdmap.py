"""HD maps, the standards for them, point cloud maps and recorded drives. Needs a GPU; most of it draws no pictures."""
import json, math, os, xml.etree.ElementTree as E, numpy as np, pytest
import streetloom
from streetloom import cli, hdmap, motion, openlabel, openscenario, pointmap, roads, standards

K = dict(cameras=None, device="cpu")
@pytest.fixture(scope="module")
def hills():
    with streetloom.make(map="hills", vehicles=30, pedestrians=20, **K) as e: yield e.map
@pytest.fixture(scope="module")
def city():
    with streetloom.make(vehicles=1, pedestrians=1, **K) as e: yield e.map
@pytest.fixture(scope="module")
def drives():
    with streetloom.make(map="hills", vehicles=30, pedestrians=20, worlds=2, **K) as e: return motion.record(e, 12, seed=5)

@pytest.mark.parametrize("name", ["hills", "city"])
def test_map_hangs_together(name, request):
    m = request.getfixturevalue(name); assert m.lanes and m.crossings and m.lights and m.signs
    for l in m.lanes.values():
        assert l["width"] > 2 and len(l["points"]) > 1
        for n in l["next"]: d = l["points"][-1, :2] - m.lanes[n]["points"][0, :2]; assert np.linalg.norm(d - np.round(d / m.size) * m.size if m.repeats else d) < 2.5
    k = next(iter(m.lights)); assert m.governs[k] and {m.color(k, t) for t in np.arange(0, 80, 1.)} == {"green", "yellow", "red"} and m.color(m.lights[k]["arm"], 5.) == m.color(k, 5.)
def test_around_and_topology(hills):
    l = max(hills.lanes.values(), key=lambda q: len(q["points"])); p = l["points"][len(l["points"]) // 2]; h = float(hdmap.heading(l["points"])[len(l["points"]) // 2]); v = hills.around(dict(x=p[0], y=p[1], z=p[2], yaw=h), 40.); own = [q for q in v["lanes"] if q["id"] == l["id"]]
    assert own and min(np.linalg.norm(q["points"][:, :2], axis=1).min() for q in own) < 1 and all(np.linalg.norm(q["points"][:, :2], axis=1).max() < 40.01 for q in v["lanes"]); a, b = hdmap.topology(v); assert a.shape == (len(v["lanes"]),) * 2 and b.shape == (len(v["lanes"]), len(v["lights"]))
@pytest.mark.parametrize("end", ["osm", "xodr"])
def test_written_and_driven(hills, tmp_path, end):
    p = hills.save(str(tmp_path / f"m.{end}")); E.parse(p); assert standards.is_lanelet2(p) == (end == "osm")
    with streetloom.make(map=p, vehicles=20, pedestrians=10, **K) as e:
        m = e.map; assert len(m.lights) == len(hills.lights) and len(m.signs) == len(hills.signs); pts = np.concatenate([l["points"] for l in m.lanes.values()])[:, :2] - m.origin; far = [np.linalg.norm(pts - (l["points"][len(l["points"]) // 2][:2] - hills.origin), axis=1).min() for l in hills.lanes.values()]; assert np.median(far) < .6 and max(far) < 2.5
        e.reset(seed=2); start = np.array([e.world(0).ego.x, e.world(0).ego.y]); bad = 0
        for _ in range(200): _, _, end_, _, i = e.step(); bad += int(end_[0])
        assert not bad
def test_geojson_and_json(hills, tmp_path):
    g = json.load(open(hills.save(str(tmp_path / "m.geojson")))); assert g["type"] == "FeatureCollection" and len(g["features"]) > 100; m = hdmap.Map.load(hills.save(str(tmp_path / "m.json"))); assert len(m.lanes) == len(hills.lanes)
    with pytest.raises(ValueError, match="ending"): hills.save("x.png")
def test_utm():
    e, n = standards.to_utm(np.array([49.]), np.array([9.]), 32); assert abs(e[0] - 500000) < 1e-6 and abs(n[0] - 5427455.7812) < 1e-3; la, lo = standards.from_utm(e + 1234., n - 4321., 32); e2, n2 = standards.to_utm(la, lo, 32); assert np.allclose([e2 - e, n2 - n], [[1234], [-4321]], atol=1e-6)
def test_lines_of_the_map_lie_on_the_paint():
    with streetloom.make(map="hills", cameras=[dict(fov=70, pitch=-20, z=1.6)], width=640, height=360, device="cpu", outputs=("semantic", "depth"), vehicles=0, pedestrians=0) as e:
        e.reset(seed=3); on = []
        for i in range(60): o = e.step()[0]
        for m in e.map.around(e.world(0).ego, 30)["marks"]:
            q = roads.see(e.camera_list[0], m["points"], o["depth"][0, 0]) if m["kind"] == "line" and m["style"] == "solid" else None
            if q and q["visible"].sum() > 5: u = q["uv"][q["visible"]].astype(int); on.append((o["semantic"][0, 0][u[:, 1].clip(0, 359), u[:, 0].clip(0, 639)] == 24).mean())
        assert on and np.mean(on) > .85
def test_point_map(tmp_path):
    with streetloom.make(map="hills", lidar=dict(real=True, beams=32, steps=1024), vehicles=20, pedestrians=10, **K) as e:
        m = pointmap.build(e, 6, seed=3, cell=.1); assert len(m) > 50000 and not np.isin(m.classes, pointmap.MOVING).any(); assert m.intensity[m.classes == 24].mean() > 1.5 * m.intensity[m.classes == 1].mean()
        l = np.concatenate([q["points"] for q in e.map.near(*m.path[-1][:2], 30)["lanes"]]); road = m.points[m.classes == 1]; k = road[::200]; d = np.linalg.norm(k[:, None, :2] - l[None, :, :2], axis=2); near = d.min(1) < .5; assert near.sum() > 5 and np.abs(k[near, 2] - l[d.argmin(1)[near], 2]).max() < .25
    for end, first in (("las", b"LASF"), ("pcd", b"# .P"), ("ply", b"ply\n")): p = m.save(str(tmp_path / f"m.{end}")); assert open(p, "rb").read(4) == first
    assert os.path.getsize(tmp_path / "m.las") == 227 + 26 * len(m); t = m.top(.2); assert all(os.path.exists(f) and os.path.exists(f[:-3] + "pgw") for f in t.save(str(tmp_path / "t"))) and (t.classes == 24).sum() > 50
    with streetloom.make(vehicles=1, pedestrians=1, **K) as e, pytest.raises(ValueError, match="LiDAR"): pointmap.build(e)

# ---- drives
def test_recorded(drives):
    assert len(drives) == 2
    for d in drives: t = d.tracks[0]; assert d.seconds == pytest.approx(12, abs=.2) and len(d.tracks) > 20 and {"car", "person"} <= {q.cls for q in d.tracks}; v = np.linalg.norm(t.velocity(d.dt)[:, :2], axis=1); assert np.abs(v[2:-2] - t.speed[2:-2]).max() < 1.
def test_waymo(drives, tmp_path):
    n = motion.save(drives, str(tmp_path), "waymo", val=0); b = open(tmp_path / "training.tfrecord-00000-of-00001", "rb").read(); i = k = 0
    while i < len(b): L = int.from_bytes(b[i:i + 8], "little"); assert int.from_bytes(b[i + 8:i + 12], "little") == motion._crc(b[i:i + 8]) and int.from_bytes(b[i + 12 + L:i + 16 + L], "little") == motion._crc(b[i + 12:i + 12 + L]); i += L + 16; k += 1
    assert n == k == 2
def test_argoverse2(drives, tmp_path):
    q = pytest.importorskip("pyarrow.parquet"); assert motion.save(drives, str(tmp_path), "argoverse2", val=0) == 2; d = next((tmp_path / "train").iterdir()); t = q.read_table(next(d.glob("*.parquet"))).to_pydict(); m = json.load(open(next(d.glob("*.json")))); assert max(t["timestep"]) == 109 and t["focal_track_id"][0] in t["track_id"] and m["lane_segments"] and "AV" in t["track_id"]
def test_argoverse2_pieces(drives):
    x, y = drives[0].tracks[0].states[100][:2]; L = motion.argoverse_map(drives[0].map, x, y)["lane_segments"]; ends = lambda q, k: np.array([[q[f"{s}_lane_boundary"][k][c] for c in "xyz"] for s in ("left", "right")]); links = 0
    for k, q in L.items():
        p = np.array([[a[c] for c in "xyz"] for a in q["centerline"]]); assert int(k) == q["id"] and np.linalg.norm(np.diff(p, axis=0), axis=1).sum() < 25.5
        for n in q["successors"]:
            if str(n) in L: links += 1; assert q["id"] in L[str(n)]["predecessors"] and np.abs(ends(q, -1) - ends(L[str(n)], 0)).max() < .3
        assert all(n is None or str(n) in L for n in (q["left_neighbor_id"], q["right_neighbor_id"]))
    assert links > len(L) / 2
def test_osi_and_openlabel(drives, tmp_path):
    d = drives[0]; d.save(str(tmp_path / "d.osi")); b = open(tmp_path / "d.osi", "rb").read(); i = n = 0
    while i < len(b): i += 4 + int.from_bytes(b[i:i + 4], "little"); n += 1
    assert i == len(b) and n == len(d.times); d.save(str(tmp_path / "d.json")); o = openlabel.read(str(tmp_path / "d.json")); assert len(o.frames) == n and len(o.boxes(o.frames[0])) > 3
def test_openscenario_there_and_back(drives, tmp_path):
    d = drives[0]; d.save(str(tmp_path / "d.xosc")); s = openscenario.load(str(tmp_path / "d.xosc"), drive_ego=True); assert not s.skipped; cars = sum(c == "car" for c, _ in s.entities.values())
    with streetloom.make(map=s.map, scenario=s, vehicles=cars, pedestrians=len(s.entities) - cars + 1, **K) as e: b = motion.record(e, 11, seed=1)[0]
    x, y = d.tracks[0], b.tracks[0]; n = min(len(x.states), len(y.states)) - 5; assert n > 150 and min(np.linalg.norm(x.states[k:n + k, :2] - y.states[:n, :2], axis=1).max() for k in range(3)) < .1
def test_commands(tmp_path, capsys):
    assert cli.main(["map", "hills", str(tmp_path / "h.osm")]) == 0 and cli.main(["map", str(tmp_path / "h.osm"), str(tmp_path / "h.xodr")]) == 0 and os.path.getsize(tmp_path / "h.xodr") > 1e5; assert cli.main(["map", "hills", "x.png"]) == 1
    assert cli.main(f"motion {tmp_path / 'm'} --seconds 10 --worlds 2 --map hills --vehicles 10 --pedestrians 5".split()) == 0 and "2 scenarios" in capsys.readouterr().out
def test_a_saved_map_keeps_its_place_and_its_credit(tmp_path):
    from osm_town import town
    plain, xodr = str(tmp_path / "town.osm"), tmp_path / "a.xodr"; town().write(tmp_path / "town.osm"); streetloom.osm.convert(plain, str(xodr)); was = standards.provenance(str(xodr)); assert was["place"] and "OpenStreetMap" in was["credit"]
    with streetloom.make(map=str(xodr), vehicles=0, pedestrians=0, **K) as e: m = e.map
    files = [m.save(str(tmp_path / n)) for n in ("b.osm", "b.xodr", "b.geojson", "b.json")]
    for f in files: assert "OpenStreetMap contributors" in open(f, encoding="utf8").read(), f
    for back in (standards.read_lanelet2(files[0]).place, standards.provenance(files[1])["place"], hdmap.Map.load(files[3]).place): assert np.allclose(back, was["place"], atol=1e-6)
    x, y = json.load(open(files[2], encoding="utf8"))["features"][0]["geometry"]["coordinates"][0][:2]; assert abs(x - was["place"][1]) < .02 and abs(y - was["place"][0]) < .02

def test_lanelets_say_who_may_use_them(tmp_path):
    """The library Lanelet2 takes a lanelet only for who is named in the key: `participant:vehicle` = yes. With `participant` = vehicle nobody may pass."""
    import xml.etree.ElementTree as E
    with streetloom.make(map="hills", cameras=None, vehicles=2, pedestrians=2, device="cpu") as e: f = e.map.save(str(tmp_path / "m.osm")); n = len(e.map.lanes)
    tags = [{t.get("k"): t.get("v") for t in r.findall("tag")} for r in E.parse(f).getroot().findall("relation")]; lets = [t for t in tags if t.get("type") == "lanelet"]; assert not any("participant" in t for t in lets)
    assert sum(t.get("participant:vehicle") == "yes" for t in lets) == n and all((t.get("participant:vehicle") == "yes") == (t["subtype"] == "road") and (t.get("participant:pedestrian") == "yes") == (t["subtype"] in ("crosswalk", "walkway")) for t in lets)

def test_no_crosswalk_gets_lost_on_the_way(tmp_path):
    """Roads with one direction have a pavement on both sides. Without the left one nobody can walk over, and six of 46 crosswalks were gone."""
    def look(m, f=None):
        with streetloom.make(map=m, cameras=None, vehicles=2, pedestrians=2, device="cpu") as e: f and e.map.save(f); return [np.asarray(c["outline"])[:, :2].mean(0) - e.map.origin[:2] for c in e.map.crossings]
    f = str(tmp_path / "m.xodr"); a = look("region", f); b = look(f); assert len(a) == len(b) == 46 and max(min(np.linalg.norm(p - q) for q in b) for p in a) < .2
    text = open(f, encoding="utf8").read(); assert "cornerLocal" in text and "cornerRoad" not in text

def test_lines_to_be_crossed_from_one_side(tmp_path):
    """A line that is solid on one side and dashed on the other may be crossed from the dashed side. That stays so in both formats, and in the words of both."""
    lane = lambda i, mark: f'<lane id="{i}" type="driving"><width sOffset="0" a="3.5" b="0" c="0" d="0"/><roadMark sOffset="0" type="{mark}" color="white" width="0.12"/></lane>'; f = tmp_path / "a.xodr"
    f.write_text(f'<OpenDRIVE><header revMajor="1" revMinor="6"/><road name="" length="400" id="1" junction="-1"><planView><geometry s="0" x="0" y="0" hdg="0.3" length="400"><line/></geometry></planView><lanes><laneSection s="0"><left>{lane(2, "solid")}{lane(1, "solid broken")}</left><center><lane id="0" type="none"><roadMark sOffset="0" type="solid solid" color="yellow" width="0.12"/></lane></center><right>{lane(-1, "broken solid")}{lane(-2, "solid")}</right></laneSection></lanes></road></OpenDRIVE>')
    def look(p, save=()):
        with streetloom.make(map=str(p), cameras=None, vehicles=1, pedestrians=0, device="cpu") as e:
            for s in save: e.map.save(str(s))
            return sorted((round(float(np.asarray(l["points"])[0, 1] - e.map.origin[1])), side, l[side]["change"]) for l in e.map.lanes.values() for side in ("left", "right") if l[side] and l[side]["same_direction"])
    a = look(f, (tmp_path / "b.osm", tmp_path / "c.xodr")); assert len(a) == 4 and sum(x[2] for x in a) == 2 and {x[1] for x in a if x[2]} == {"left", "right"}
    for p in ("b.osm", "c.xodr"): assert [x[1:] for x in look(tmp_path / p)] == [x[1:] for x in a], p
    import re; said = re.findall(r'<lane id="(-?1)".*?<roadMark [^>]*type="([a-z ]+)"[^>]*laneChange="(\w+)"', (tmp_path / "c.xodr").read_text(), re.S); assert len(said) == 2
    for i, mark, change in said: assert change == ("increase" if (mark == "broken solid") == (int(i) > 0) else "decrease"), (i, mark, change)          # the first word is the side of the middle; numbers of lanes grow to the left
def test_saved_roads_meet_without_gaps(hills, tmp_path):
    """The edges of a lane go on where the next lane begins, also from a road with lanes of 3.5 m to one of 3.25 m: the rule `contact_point_no_horizontal_gaps` of ASAM."""
    R = {r.get("id"): r for r in E.parse(hills.save(str(tmp_path / "m.xodr"))).getroot().iter("road")}; far = []
    def edges(r, end, lane):
        g = r.findall("planView/geometry")[-1 if end else 0]; x, y, h = (float(g.get(k)) for k in ("x", "y", "hdg")); c = g[0]; u, v, du, dv = (float(g.get("length")) if end else 0., 0., 1., 0.) if c.tag == "line" else [f(n) for n in "UV" for f in [lambda n: sum(float(c.get(k + n)) for k in ("abcd" if end else "a"))]] + [float(c.get("b" + n)) + (2 * float(c.get("c" + n)) + 3 * float(c.get("d" + n)) if end else 0) for n in "UV"]
        x, y, h = x + u * math.cos(h) - v * math.sin(h), y + u * math.sin(h) + v * math.cos(h), h + math.atan2(dv, du); way = 1 if lane > 0 else -1; w = {int(l.get("id")): float(l.find("width").get("a")) + (float(l.find("width").get("b")) * float(r.get("length")) if end else 0) for l in r.iter("lane") if l.find("width") is not None}
        return [np.array([x - t * math.sin(h), y + t * math.cos(h)]) for t in (way * sum(w[way * i] for i in range(1, n + 1)) for n in (abs(lane) - 1, abs(lane)))]
    for r in R.values():
        for tag, end in (("predecessor", False), ("successor", True)):
            k = r.find("link/" + tag)
            if r.get("junction") == "-1" or k is None or k.get("elementType") != "road": continue
            for l in r.iter("lane"):
                if l.find("link/" + tag) is not None: a, b = edges(r, end, int(l.get("id"))), edges(R[k.get("elementId")], k.get("contactPoint") == "end", int(l.find("link/" + tag).get("id"))); far.append(min(max(np.linalg.norm(a[0] - b[i]), np.linalg.norm(a[1] - b[1 - i])) for i in (0, 1)))
    assert len(far) > 100 and max(far) < .02 and np.mean(np.array(far) < .01) > .95
