"""Writes maps/region.osm, an invented region in the form of an OpenStreetMap file, and converts it to maps/region.xodr.

A river divides it. North: a dense city with one-way streets, a junction of six roads, and a place where an underpass, streets and
a viaduct lie over each other. South: a suburb of houses with gardens. East: a motorway with an interchange on three levels,
and countryside with fields, woods and dirt tracks. The river is crossed by bridges, a tunnel and a ferry."""
import math, os, sys
from xml.sax.saxutils import quoteattr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "python"))
from streetloom import osm
LAT, LON = 20.0, 10.0
nodes, tags, ways = {}, {}, []
def node(x, y, **t): k = (round(x, 2), round(y, 2)); nodes.setdefault(k, len(nodes) + 1); tags.setdefault(k, {}).update(t); return k
def way(pts, **t): ways.append(([node(*p) for p in pts], {k.replace("__", ":"): str(v) for k, v in t.items()}))
def smooth(pts, step=30.0):
    """A soft curve through the points (Catmull-Rom), which stay on it."""
    out = []; p = [pts[0], *pts, pts[-1]]
    for a, b, c, d in zip(p, p[1:], p[2:], p[3:]):
        n = max(int(math.dist(b, c) / step), 1)
        for i in range(n): t = i / n; out.append(b if i == 0 else tuple(.5 * (2 * b[k] + (c[k] - a[k]) * t + (2 * a[k] - 5 * b[k] + 4 * c[k] - d[k]) * t * t + (3 * b[k] - a[k] - 3 * c[k] + d[k]) * t ** 3) for k in (0, 1)))
    return [*out, pts[-1]]
def shore(x): return -60 + 25 * math.sin(x / 300)                          # the middle of the river
def area(pts, **t): way([*pts, pts[0]], **t)
def box(x0, y0, x1, y1, **t): area([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], **t)

# ---- the river and the ferry
xs = range(-1100, 1701, 50); area([(x, shore(x) + 50) for x in xs] + [(x, shore(x) - 50) for x in reversed(xs)], natural="water", water="river", name="River")
way([(420, shore(420) + 38), (420, shore(420) - 38)], route="ferry", name="River ferry")

# ---- the city
X, Y = [-600, -420, -240, -60, 150, 360], [40, 300, 450, 600, 750]; lit = lambda x, y: node(x, y, highway="traffic_signals"); street = dict(highway="residential", parking__both="lane")
way([(x, 40) for x in X[:2]] + [(-60, 40), (150, 40), (360, 40), (400, 30), (420, 5)], highway="tertiary", name="Quay Road")
way([(x, 300) for x in X[:4]] + [(-20, 300)], highway="primary", lanes=4, name="Harbour Avenue"); way([(320, 300), (360, 300)], highway="primary", lanes=4, name="Harbour Avenue")
low = dict(highway="primary", lanes=4, sidewalk="no", name="Harbour Underpass"); way([(-20, 300), (60, 300)], **low); way([(60, 300), (124, 300)], layer=-1, **low); way([(124, 300), (176, 300)], tunnel="yes", layer=-1, **low); way([(176, 300), (240, 300)], layer=-1, **low); way([(240, 300), (320, 300)], **low)
side = dict(highway="secondary_link", oneway="yes", lanes=1, sidewalk="right", name="Harbour Avenue"); way([(-20, 300), (12, 287.5), (150, 287.5), (288, 287.5), (320, 300)], **side); way([(320, 300), (288, 312.5), (150, 312.5), (12, 312.5), (-20, 300)], **side)
way([(x, 450) for x in X] + [(520, 450)], highway="secondary", lanes=4, name="Station Street")
way([(x, 600) for x in X], oneway="yes", lanes=2, name="Mill Street", **street); way([(x, 750) for x in reversed(X)], oneway="yes", lanes=2, name="Garden Street", **street)
way([(-600, y) for y in reversed(Y)], oneway="yes", lanes=2, name="West Street", **street); way([(-420, y) for y in Y], oneway="yes", lanes=2, name="Church Street", **street)
way([(-240, y) for y in Y[1:]], highway="tertiary", name="Tower Street"); way([(-60, y) for y in Y], highway="secondary", lanes=2, name="Bridge Street"); way([(150, 40), (150, 287.5), (150, 312.5), (150, 450), (150, 600), (150, 750)], highway="tertiary", name="Market Street"); way([(360, y) for y in Y], highway="tertiary", name="East Street")
way([(150, 750), (-60, 600), (-240, 450)], highway="tertiary", name="Star Street")
way([(-600, 450), (-760, 470), (-860, 560), (-860, 750), (-740, 840), (-600, 750)], highway="tertiary", name="Ring Road")
for x, y in [(-420, 300), (-240, 300), (-60, 300), (-420, 450), (-240, 450), (-60, 450), (150, 450), (360, 450), (-60, 600), (360, 300), (150, 287.5), (150, 312.5), (520, 450), (790, 450), (-60, -160)]: lit(x, y)
box(-412, 612, -248, 740, leisure="park", name="City Park")

# ---- across the river: a bridge, a tunnel and a viaduct
way([(-60, 40), (-60, 14)], highway="secondary", lanes=2, name="Bridge Street"); way([(-60, 14), (-60, -136)], highway="secondary", lanes=2, name="Bridge Street", bridge="yes", layer=1); way([(-60, -136), (-60, -160)], highway="secondary", lanes=2, name="Bridge Street")
low = dict(highway="secondary", lanes=2, sidewalk="no", name="River Tunnel"); way([(-240, 300), (-240, 90)], **low); way([(-240, 90), (-240, -210)], tunnel="yes", layer=-1, **low); way([(-240, -210), (-240, -330)], **low)
high = dict(highway="secondary", lanes=2, sidewalk="no", name="High Road"); way([(205, 600), (205, 520)], **high); way([(205, 520), (205, -250)], bridge="yes", layer=1, **high); way([(205, -250), (205, -330)], **high)
for w, t in ways:                                                          # the viaduct lands on this street
    if t.get("name") == "Mill Street": w.insert(w.index((150, 600)) + 1, node(205, 600))

# ---- the motorway and its interchange
motor = dict(highway="motorway", lanes=2, oneway="yes", ref="M 1"); up = dict(bridge="yes", layer=1)
for x, d in ((640, -1), (668, 1)):
    for a, b, t in ((1050, 760, {}), (760, 140, {}), (140, 60, {}), (60, 20, {}), (20, -200, up), (-200, -1000, {})):
        p = [(x, a), *[(x, y) for y in range((a - 1) // 100 * 100, b, -100)], (x, b)]; way(p[::-d], **motor, **t)
way([(520, 450), (600, 450)], highway="trunk", lanes=4, name="East Way"); way([(600, 450), (750, 450)], highway="trunk", lanes=4, name="East Way", **up); way([(750, 450), (790, 450), (900, 450), (978, 450)], highway="trunk", lanes=4, name="East Way")
ramp = dict(highway="motorway_link", oneway="yes", lanes=1)
way(smooth([(640, 760), (618, 690), (565, 540), (520, 450)]), **ramp); way(smooth([(520, 450), (565, 360), (618, 210), (640, 140)]), **ramp); way(smooth([(668, 140), (690, 210), (745, 360), (790, 450)]), **ramp); way(smooth([(790, 450), (752, 540), (694, 690), (668, 760)]), **ramp)
fly = smooth([(668, 60), (703, 180), (726, 330), (722, 470), (690, 585), (620, 655), (520, 672), (430, 645), (360, 600)]); a, b = (fly.index(k) for k in ((703, 180), (430, 645))); way(fly[:a + 1], **ramp); way(fly[a:b + 1], bridge="yes", layer=2, **ramp); way(fly[b:], **ramp)

# ---- a roundabout and the countryside
ring = [(1000 + 22 * math.cos(math.radians(a)), 450 + 22 * math.sin(math.radians(a))) for a in range(180, 540, 30)]; way([*ring, ring[0]], highway="tertiary", junction="roundabout", oneway="yes", lanes=1)
rural = dict(highway="tertiary", sidewalk="no", maxspeed=70); lane = dict(highway="unclassified", sidewalk="no", maxspeed=50); track = dict(highway="track", surface="dirt")
way(smooth([ring[3 + 6], (1010, 560), (1060, 690), (1010, 820), (900, 900), (820, 1000)]), name="Hill Road", **rural)
way(smooth([ring[6], (1100, 440), (1200, 380), (1300, 300)]), name="Fen Road", **rural)
south = smooth([ring[3], (990, 330), (1040, 200), (1040, 30)]); way(south, name="Fen Road", **rural); way([(1040, 30), (1040, -140)], bridge="yes", layer=1, name="Fen Road", **rural); way([(1040, -140), (1040, -160)], name="Fen Road", **rural)
way(smooth([(-60, -160), (205, -160), (420, -160), (560, -160), (740, -160), (900, -175), (1040, -160), (1200, -200), (1290, -320)]), name="South Bank", **rural); way([(420, -160), (420, -132)], highway="unclassified", sidewalk="no", name="Ferry Lane")
way(smooth([(1040, -160), (1010, -300), (1060, -440), (980, -560), (900, -700), (740, -706)]), name="Farm Road", **lane); way([(740, -706), (712, -706)], name="Farm Road", **lane); way([(712, -706), (598, -706)], name="Farm Road", **lane, **up); way(smooth([(598, -706), (470, -690), (390, -600), (380, -480), (205, -330)]), name="Farm Road", **lane)
way(smooth([(560, -160), (540, -260), (470, -330), (520, -430), (440, -500), (380, -480)]), name="Forest Track", **track); way(smooth([(900, -175), (880, -290), (940, -390), (850, -470), (890, -590), (900, -700)]), name="Long Track", **track); way(smooth([(1060, 690), (1160, 720), (1180, 830), (1100, 920), (1010, 820)]), name="Hill Track", **track)
box(820, 90, 1330, 430, landuse="farmland"); box(820, 560, 1330, 1010, landuse="farmland"); box(700, -700, 1330, -185, landuse="farmland"); box(300, -1000, 600, -720, landuse="farmland"); box(720, -1000, 1330, -730, landuse="meadow")
area([(400, -210), (610, -210), (610, -660), (500, -650), (420, -560), (400, -400)], natural="wood"); area([(1090, 600), (1250, 640), (1280, 900), (1130, 980), (1060, 900)], natural="wood")

# ---- the suburb
home = dict(highway="residential", maxspeed=30, parking__both="no"); sx = [-600, -420, -240, -60, 205]
way(smooth([(-700, -170), (-600, -160), (-420, -150), (-240, -160), (-60, -160)]), highway="tertiary", name="South Bank")
way(smooth([(-600, -340), (-420, -320), (-240, -330), (-60, -345), (205, -330)]), highway="tertiary", name="Orchard Road"); way(smooth([(-600, -500), (-420, -485), (-240, -510), (-60, -490), (120, -510)]), name="Elm Street", **home); way(smooth([(-600, -640), (-420, -660), (-240, -645), (-60, -665)]), name="Oak Street", **home)
for x, ys in ((-600, (-160, -340, -500, -640)), (-420, (-150, -320, -485, -660)), (-240, (-330, -510, -645)), (-60, (-160, -345, -490, -665))): way(smooth([(x, y) for y in ys]), name=f"{'Ash Birch Cedar Dove'.split()[sx.index(x)]} Lane", **home)
way(smooth([(120, -510), (150, -430), (205, -330)]), name="Elm Street", **home); way(smooth([(120, -510), (110, -600), (30, -680), (-60, -665)]), name="Elm Street", **home); way(smooth([(205, -330), (205, -240), (205, -160)][:1] + [(290, -300), (300, -220), (205, -160)]), name="Park Lane", **home)
area([(-760, -135), (150, -135), (290, -200), (330, -330), (180, -720), (-760, -720)], landuse="residential", residential="detached")

def write(path):
    p = osm.Plane(LAT, LON); la = math.degrees(1 / p.m); lo = math.degrees(1 / (p.n * math.cos(math.radians(LAT)))); T = lambda t: "".join(f"<tag k={quoteattr(k)} v={quoteattr(v)}/>" for k, v in t.items())
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<!-- An invented place, written by tools/make_region.py. Not data of OpenStreetMap. -->\n<osm version="0.6" generator="make_region.py">\n')
        for k, i in nodes.items(): f.write(f'<node id="{i}" lat="{LAT + k[1] * la:.8f}" lon="{LON + k[0] * lo:.8f}">{T(tags[k])}</node>\n')
        for i, (r, t) in enumerate(ways): f.write(f'<way id="{i + 1}">{"".join(f"<nd ref=%s/>" % quoteattr(str(nodes[n])) for n in r)}{T(t)}</way>\n')
        f.write("</osm>\n")
if __name__ == "__main__":
    maps = os.path.join(HERE, "..", "maps"); write(os.path.join(maps, "region.osm")); r = osm.convert(os.path.join(maps, "region.osm"), os.path.join(maps, "region.xodr"), tracks=True)
    import re; p = os.path.join(maps, "region.xodr"); t = open(p, encoding="utf8").read(); open(p, "w", encoding="utf8", newline="\n").write(re.sub(r"<!-- Contains information.*?-->", "<!-- An invented place, written by tools/make_region.py. Not data of OpenStreetMap. -->", t, count=1))
    print(f"{r['kilometres']} km of road, {r['roads']} roads, {r['junctions']} junctions, {r['lights']} with lights")
    for k, n in r["notes"].items(): print(f"  {n} x {k}")
