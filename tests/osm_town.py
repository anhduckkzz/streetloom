"""An invented town as an OpenStreetMap file, with what makes real ones hard: a dual carriageway across streets, a roundabout, a
motorway on a bridge with ramps, one-way streets, turn lanes, lanes that end, turn restrictions, a tunnel, dead ends, bends."""
import math, random

class Town:
    def __init__(self, lat=0.5, lon=0.5): self.lat, self.lon, self.nodes, self.ways, self.rels = lat, lon, {}, [], []
    def node(self, x, y, **t): k = len(self.nodes) + 1; self.nodes[k] = (x, y, t); return k
    def way(self, refs, highway, **t): k = 1000 + len(self.ways); self.ways.append((k, list(refs), dict(highway=highway, **{a.replace("__", ":"): b for a, b in t.items()}))); return k
    def ban(self, kind, a, via, b): self.rels.append((kind, a, via, b))
    def mirrored(self):
        """The same town in a mirror: for traffic that keeps left."""
        sw = lambda v: v.replace("left", "?").replace("right", "left").replace("?", "right"); o = Town(self.lat, self.lon); o.nodes = {k: (-x, y, t) for k, (x, y, t) in self.nodes.items()}; o.rels = [(sw(k), a, v, b) for k, a, v, b in self.rels]
        o.ways = [(k, r, {a: "|".join(sw(q) for q in v.split("|")[::-1]) if a.startswith("turn") else v for a, v in t.items()}) for k, r, t in self.ways]; return o
    def write(self, path):
        q = lambda t: "".join(f'<tag k="{k}" v="{v}"/>' for k, v in t.items()); mx, my = 111319.49 * math.cos(math.radians(self.lat)), 110574.3
        with open(path, "w", encoding="utf-8") as f:
            f.write('<?xml version="1.0" encoding="UTF-8"?>\n<osm version="0.6" generator="streetloom test, invented">\n')
            for k, (x, y, t) in self.nodes.items(): f.write(f'<node id="{k}" lat="{self.lat + y / my:.8f}" lon="{self.lon + x / mx:.8f}">{q(t)}</node>\n')
            for k, r, t in self.ways: f.write(f'<way id="{k}">' + "".join(f'<nd ref="{n}"/>' for n in r) + q(t) + "</way>\n")
            for i, (kind, a, via, b) in enumerate(self.rels): f.write(f'<relation id="{i + 1}"><member type="way" ref="{a}" role="from"/><member type="node" ref="{via}" role="via"/><member type="way" ref="{b}" role="to"/>{q(dict(type="restriction", restriction=kind))}</relation>\n')
            f.write("</osm>\n")
        return path

def town(seed=3):
    t = Town(); r = random.Random(seed); j = lambda s: r.uniform(-s, s); N = {}
    X, Y = [0, 150, 310, 470, 620], [0, 140, 290, 440]
    for i, x in enumerate(X):
        for k, y in enumerate(Y): N[i, k] = t.node(x + j(18), y + j(18))
    def street(a, b, bend=6): (x0, y0, _), (x1, y1, _) = t.nodes[a], t.nodes[b]; return [a, *(t.node(x0 + (x1 - x0) * f + j(bend), y0 + (y1 - y0) * f + j(bend)) for f in (.3, .55, .8)), b]
    for k in (0, 2, 3):
        for i in range(4): t.way(street(N[i, k], N[i + 1, k]), "residential" if k != 2 else "tertiary", name=f"Row {k}", **({"parking__both": "lane"} if k == 0 else {}))
    for i in (0, 2, 4):
        for k in range(3):
            if (i, k) not in ((2, 0), (2, 1)): t.way(street(N[i, k], N[i, k + 1]), "residential", name=f"Column {i}", maxspeed="30")
    for k in range(3): t.way(street(N[1, k], N[1, k + 1]), "unclassified", name="One Way", oneway="yes", lanes="1" if k else "2")
    for k in range(3): t.way(street(N[3, k + 1], N[3, k]), "unclassified", name="Other Way", oneway="yes")

    # row 1 is an ordinary street with turn lanes
    a = t.way(street(N[0, 1], N[1, 1]), "secondary", name="Main", lanes="3", lanes__forward="2", lanes__backward="1", turn__lanes__forward="left|through;right", maxspeed="50"); b = t.way(street(N[1, 1], N[2, 1]), "secondary", name="Main", lanes="4", maxspeed="50"); t.way(street(N[2, 1], N[3, 1]), "secondary", name="Main", lanes="4"); t.way(street(N[3, 1], N[4, 1]), "secondary", name="Main", lanes="2")
    for i in (1, 2, 3): t.nodes[N[i, 1]][2]["highway"] = "traffic_signals"
    t.nodes[N[2, 2]][2]["highway"] = "stop"; t.nodes[t.ways[1][1][2]][2].update(highway="crossing", crossing="zebra")
    # a roundabout south of the town, 18 m in radius, four arms
    x2, y2, _ = t.nodes[N[2, 0]]; cx, cy = x2, y2 - 130; ring = [t.node(cx + 18 * math.cos(2 * math.pi * k / 16), cy + 18 * math.sin(2 * math.pi * k / 16)) for k in range(16)]; t.way(ring + ring[:1], "tertiary", junction="roundabout", name="Circle"); t.way([N[2, 0], t.node(cx + 2, cy + 70), ring[4]], "tertiary", name="South")
    for k, (dx, dy) in ((0, (1, 0)), (8, (-1, 0)), (12, (0, -1))): t.way([ring[k], t.node(cx + 90 * dx + j(5), cy + 90 * dy + j(5)), t.node(cx + 220 * dx, cy + 220 * dy)], "tertiary", name=f"Arm {k}")
    # dual carriageway north of the town, crossed by column 4 and joined by column 0
    y3 = 560; up = {}
    for name, dy, xs in (("e", 0, (-200, 0, 620, 900)), ("w", 15, (900, 620, 0, -200))): v = [t.node(x + (j(2) if 0 < x < 620 else 0), y3 + dy) for x in xs]; up[name] = v; t.way(v, "primary", name="Ring Road", oneway="yes", lanes="2", maxspeed="60")
    for i, k in ((0, 1), (4, 2)): t.way([N[i, 3], up["e"][k]], "tertiary", name=f"Gate {i}"); t.way([up["e"][k], up["w"][3 - k]], "tertiary", name=f"Gate {i}")
    t.way([up["w"][1], t.node(620, y3 + 130), t.node(640, y3 + 200)], "tertiary", name="North"); t.nodes[up["e"][2]][2]["highway"] = t.nodes[up["w"][1]][2]["highway"] = "traffic_signals"
    # a motorway over the southern arm, with an exit and an entry
    y4 = cy - 150; m = [t.node(x, y4 + 8 * math.sin(x / 300)) for x in range(-400, 1101, 100)]; bridge = 7; mw = dict(oneway="yes", ref="M1", maxspeed="100"); t.way(m[:4], "motorway", lanes="3", **mw); t.way(m[3:bridge], "motorway", lanes="2", **mw); t.way(m[bridge - 1:bridge + 3], "motorway", lanes="2", bridge="yes", layer="1", **mw); t.way(m[bridge + 2:bridge + 5], "motorway", lanes="2", **mw); t.way(m[bridge + 4:], "motorway", lanes="3", **mw)
    armw = next(w for w in t.ways if w[2].get("name") == "Arm 8")[1]; arme = next(w for w in t.ways if w[2].get("name") == "Arm 0")[1]; X = lambda n: t.nodes[n]
    t.way([m[3], t.node(-20, y4 + 14), t.node(40, y4 + 60), armw[1]], "motorway_link", oneway="yes"); t.way([arme[1], t.node(cx + 170, y4 + 70), t.node(X(m[bridge + 4])[0] - 90, y4 + 20), m[bridge + 4]], "motorway_link", oneway="yes")
    # a tunnel under row 3, a winding dead end, stubs, a lone road, a closed loop, what must be left out
    x0, yy, _ = t.nodes[N[4, 3]]; u = [t.node(X(N[2, 3])[0] + 80, X(N[2, 3])[1] - 75), t.node(X(N[2, 3])[0] + 75, X(N[2, 3])[1] + 70)]; t.way([u[0], u[1]], "residential", tunnel="yes", layer="-1"); t.way([t.ways[6][1][2], u[0]], "residential")
    p = [N[4, 0]] + [t.node(X(N[4, 0])[0] + 30 + 40 * math.sin(k * .9), X(N[4, 0])[1] - 25 * k) for k in range(1, 9)]; t.way(p, "residential", lanes="1", name="Snake"); t.way([N[0, 0], t.node(X(N[0, 0])[0] - 9, X(N[0, 0])[1] - 9)], "residential"); t.way([t.node(-300, 0), t.node(-280, 0)], "residential"); t.way([N[0, 2], t.node(-60, 300)], "footway"); t.way([N[0, 2], t.node(-60, 280)], "service", service="driveway")
    c = [t.node(-250 + 40 * math.cos(k * math.pi / 6), 250 + 40 * math.sin(k * math.pi / 6)) for k in range(12)]; t.way(c + c[:1], "residential", name="Loop")
    t.ban("no_left_turn", a, N[1, 1], next(w[0] for w in t.ways if w[2].get("name") == "One Way" and w[1][0] == N[1, 1])); return t
