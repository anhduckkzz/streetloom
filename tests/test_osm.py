"""OpenStreetMap import, on an invented town. Without cameras: nothing here touches the GPU."""
import json, math, xml.etree.ElementTree as ET
import numpy as np, pytest
import streetloom
from streetloom import osm
from osm_town import Town, town

class Map:
    """Just enough OpenDRIVE to ask where a lane is."""
    def __init__(self, path): self.text = open(path, encoding="utf-8").read(); self.root = ET.fromstring(self.text); self.roads = {r.get("id"): r for r in self.root.iter("road")}; self.junctions = list(self.root.iter("junction"))
    @staticmethod
    def last(rows, s, key="s"): return [r for r in rows if float(r.get(key)) <= s + 1e-6][-1]
    @staticmethod
    def cubic(r, d): a, b, c, e = (float(r.get(k)) for k in "abcd"); return a + d * (b + d * (c + d * e))
    def length(self, r): return float(self.roads[r].get("length"))
    def pose(self, r, s):
        g = self.last(self.roads[r].findall("planView/geometry"), s); x, y, h, L = (float(g.get(k)) for k in ("x", "y", "hdg", "length")); d = s - float(g.get("s")); k = g[0]
        if k.tag == "line": u, v, t = d, 0., 0.
        elif k.tag == "arc": c = float(k.get("curvature")); u, v, t = math.sin(c * d) / c, (1 - math.cos(c * d)) / c, c * d
        else:
            p = d / L if k.get("pRange") == "normalized" else d; q = {n: float(k.get(n)) for n in ("aU", "bU", "cU", "dU", "aV", "bV", "cV", "dV")}; f = lambda w: q["a" + w] + p * (q["b" + w] + p * (q["c" + w] + p * q["d" + w])); f1 = lambda w: q["b" + w] + p * (2 * q["c" + w] + 3 * p * q["d" + w]); u, v, t = f("U"), f("V"), math.atan2(f1("V"), f1("U"))
        return x + u * math.cos(h) - v * math.sin(h), y + u * math.sin(h) + v * math.cos(h), h + t
    def height(self, r, s):
        e = self.roads[r].findall("elevationProfile/elevation"); return self.cubic(k := self.last(e, s), s - float(k.get("s"))) if e else 0.
    def lane(self, r, s, lane):
        """Middle and width of a lane."""
        x, y, h = self.pose(r, s); o = self.roads[r].findall("lanes/laneOffset"); t = self.cubic(k := self.last(o, s), s - float(k.get("s"))) if o else 0.; sec = self.last(self.roads[r].findall("lanes/laneSection"), s); s0 = float(sec.get("s")); side = {int(l.get("id")): l for l in sec.iter("lane")}; sg = 1 if lane > 0 else -1
        for i in range(1, abs(lane) + 1): w = self.cubic(k := self.last(side[sg * i].findall("width"), s - s0, "sOffset"), s - s0 - float(k.get("sOffset"))); t += sg * w * (1 if i < abs(lane) else .5)
        return np.array([x - t * math.sin(h), y + t * math.cos(h), self.height(r, s)]), w

@pytest.fixture(scope="module")
def made(tmp_path_factory):
    d = tmp_path_factory.mktemp("osm"); t = town(); a, b = t.write(d / "town.osm"), t.mirrored().write(d / "left.osm"); return dict(town=t, src=a, right=(osm.convert(a, d / "town.xodr"), Map(d / "town.xodr"), d / "town.xodr"), left=(osm.convert(b, d / "left.xodr", left_hand=True), Map(d / "left.xodr"), d / "left.xodr"))

@pytest.mark.parametrize("side", ["right", "left"])
def test_lanes_meet_in_every_junction(made, side):
    _, m, _ = made[side]; n = 0; assert len(m.junctions) > 20
    for j in m.junctions:
        for c in j.iter("connection"):
            r = c.get("connectingRoad"); road = m.roads[r]; ends = (road.find("link/predecessor"), 0.), (road.find("link/successor"), m.length(r)); assert ends[0][0].get("elementId") == c.get("incomingRoad")
            for lane in [l for l in road.iter("lane") if l.get("type") == "driving"]:
                for (link, s), tag in zip(ends, ("predecessor", "successor")):
                    other = int(lane.find("link/" + tag).get("id")); o = link.get("elementId"); p, w = m.lane(r, s, int(lane.get("id"))); q, v = m.lane(o, 0. if link.get("contactPoint") == "start" else m.length(o), other)
                    assert np.abs(p - q).max() < .02 and abs(w - v) < .02, (r, o, p - q, w, v); n += 1
    assert n > 200

def test_lanes_go_on_where_their_number_changes(tmp_path):
    t = Town(); x, lanes = [0, 90, 180, 190, 260, 268, 400, 500], [2, 4, 3, 2, 3, 2, 1]; v = [t.node(a, 20 * math.sin(a / 90)) for a in x]
    for a, b, n in zip(v, v[1:], lanes): t.way([a, b], "secondary", oneway="yes", lanes=str(n))
    osm.convert(t.write(tmp_path / "x.osm"), tmp_path / "x.xodr"); m = Map(tmp_path / "x.xodr"); (r, road), = m.roads.items(); sec = road.findall("lanes/laneSection"); assert len(sec) >= 4
    at = [float(q.get("s")) for q in sec] + [m.length(r)]; assert min(np.diff(at)) > 23                    # room for lanes to begin and end
    for a, b in zip(sec, sec[1:]):
        s = float(b.get("s")); A, B = ([int(l.get("id")) for l in q.iter("lane") if l.get("type") == "driving"] for q in (a, b)); on = {int(l.get("id")): int(l.find("link/successor").get("id")) for l in a.iter("lane") if l.find("link/successor") is not None}; assert len(on) == min(len(A), len(B))
        for i, k in on.items(): assert np.abs(m.lane(r, s - 1e-5, i)[0] - m.lane(r, s, k)[0]).max() < .02
        for i in set(A) - set(on): assert m.lane(r, s - 1e-5, i)[1] < .01
        for k in set(B) - set(on.values()): assert m.lane(r, s, k)[1] < .01

def test_a_mirror_changes_nothing_but_the_side(made):
    (a, m, _), (b, k, _) = made["right"], made["left"]; assert a == b
    assert {r.get("rule") for r in m.roads.values()} == {"RHT"} and {r.get("rule") for r in k.roads.values()} == {"LHT"}
    L = lambda m: sorted(round(m.length(r), 2) for r in m.roads); assert L(m) == pytest.approx(L(k), abs=.05)

def test_what_the_file_says_is_in_the_map(made):
    info, m, _ = made["right"]; assert info["lights"] == 3 and info["kilometres"] > 9 and osm.CREDIT.split(",")[0] in m.text and "geoReference" in m.text
    speeds = {round(float(s.get("max"))) for s in m.root.iter("speed")}; assert {30, 50, 60, 100} <= speeds
    h = [m.height(r, s) for r in m.roads for s in np.arange(0, m.length(r), 5.)]; assert max(h) == pytest.approx(osm.CLEARANCE, abs=.6) and min(h) == pytest.approx(-osm.CLEARANCE, abs=.6)
    steep = [abs(m.height(r, s + 1) - m.height(r, s)) for r in m.roads for s in np.arange(0, m.length(r) - 1, 2.)]; assert max(steep) < .1
    assert sum(o.get("type") == "crosswalk" for o in m.root.iter("object")) > 5 and {"1000001"} <= {s.get("type") for s in m.root.iter("signal")}
    middle = [np.hypot(*(np.array(m.pose(r, m.length(r) / 2)[:2]) - m.pose(r, 0)[:2])) for r in m.roads]; assert len(middle) == len(m.roads)

def test_turn_restrictions(tmp_path):
    def ways(kind=None):
        t = Town(); c = t.node(0, 0); w = [t.way([c, t.node(100 * x, 100 * y)], "residential") for x, y in ((1, 0), (0, 1), (-1, 0), (0, -1))]
        if kind: t.ban(kind, w[3], c, w[2])                                 # from the south, to the west: a left turn
        osm.convert(t.write(tmp_path / "x.osm"), tmp_path / "x.xodr"); return sum(1 for _ in Map(tmp_path / "x.xodr").root.iter("connection"))
    n = ways(); assert ways("no_left_turn") == n - 1 and ways("only_left_turn") == n - 2

def test_overpass_json_is_the_same(made, tmp_path):
    n, w, r, _ = osm.load(made["src"]); e = [dict(type="node", id=k, lat=a, lon=o, tags=t) for k, (a, o, t) in n.items()] + [dict(type="way", id=k, nodes=q, tags=t) for k, q, t in w] + [dict(type="relation", id=i, members=[dict(type=a, ref=b, role=c) for a, b, c in q], tags=t) for i, (q, t) in enumerate(r)]
    (tmp_path / "t.json").write_text(json.dumps(dict(elements=e)), encoding="utf-8"); osm.convert(tmp_path / "t.json", tmp_path / "t.xodr"); assert (tmp_path / "t.xodr").read_bytes() == made["right"][2].read_bytes()

def test_buildings(tmp_path):
    t = Town(); t.way([t.node(0, 0), t.node(300, 0)], "residential"); box = lambda x, y, w, d: [t.node(x + a * w, y + b * d) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
    def add(x, y, w=8, d=12, **tags): r = box(x, y, w, d); k = t.way(r + r[:1], "x", **tags); t.ways[-1][2].pop("highway"); return k
    for i in range(8): add(10 + 30 * i, 15, building="yes", height=f"{6 + i} m")
    add(20, -40, building="yes", building__levels="4"); add(60, -40, building="garage"); add(100, -40, building="no"); add(140, -40, building="yes", location="underground"); add(0, 900, building="yes")
    got = lambda **k: (osm.convert(t.write(tmp_path / "b.osm"), tmp_path / "b.xodr", **k), [u.get("value").split(";") for u in Map(tmp_path / "b.xodr").root.iter("userData") if u.get("code") == "building"])
    r, b = got(); assert r["buildings"] == len(b) == 10 and [float(h) for h, _ in b] == [*(6. + i for i in range(8)), 13.8, 2.8] and [v for k, v in r["notes"].items() if "guessed" in k] == [1]
    p = np.array([[float(x) for x in q.split(",")] for q in b[0][1].split()]); assert p.shape == (4, 2) and np.allclose(np.ptp(p, 0), (8, 12), atol=.03)
    assert got(houses=False)[1] == []; m = np.array([[float(x) for x in q.split(",")] for q in got(left_hand=True)[1][0][1].split()]); assert np.allclose(np.ptp(m, 0), (8, 12), atol=.03)
    t.ways = t.ways[:3]; assert got()[1] == [] and len(got(houses=True)[1]) == 2      # too few for the length of road

def test_buildings_stand_and_damaged_ones_are_named(made, tmp_path, capfd):
    s = made["right"][2].read_text(encoding="utf-8"); add = "".join(f'<userData code="building" value="{v}"/>' for v in ("9;40,60 48,60 48,72 40,72", "9;1,2 3", "-4;0,0 9,0 9,9", "30;80,60 100,60 100,80 80,80")); (tmp_path / "h.xodr").write_text(s.replace("</header>", add + "</header>"), encoding="utf-8")
    env = streetloom.make(map=str(tmp_path / "h.xodr"), cameras=None, device="cpu", vehicles=8, pedestrians=8); env.reset(seed=1); env.step(); env.close(); assert "skipped 2 x building with damaged points" in capfd.readouterr().err

def test_files_that_are_no_map(tmp_path):
    for name, text, what in (("a.osm", "not xml at all", "neither"), ("b.osm", "<gpx></gpx>", "not <osm>"), ("c.osm", '<osm><node id="1" lat="1" lon="1"/></osm>', "no roads")):
        (tmp_path / name).write_text(text)
        with pytest.raises(ValueError, match=what): osm.convert(tmp_path / name, tmp_path / "o.xodr")
    assert not (tmp_path / "o.xodr").exists()

@pytest.mark.parametrize("side", ["right", "left"])
def test_traffic_drives_on_it(made, side):
    K = dict(cameras=None, device="cpu", vehicles=24, pedestrians=20, worlds=4); env = streetloom.make(map=str(made["src"] if side == "right" else made[side][2]), **K); env.reset(seed=2); hit, far = 0, 0.
    for _ in range(600): _, _, _, _, i = env.step(); hit += int(np.count_nonzero(i["flags"] & (streetloom.HIT_VEHICLE | streetloom.OFF_ROAD))); far += float(env._ego[:, streetloom.EGO.index("speed")].sum()) * .05
    assert hit == 0 and far > 400; env.close()
