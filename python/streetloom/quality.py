"""Checks labels against the truth, whoever made them: people, a company or a network.

    r = streetloom.quality.compare("out/coco/annotations/val.json", "from_the_annotators.json"); print(r)      # COCO, OpenLABEL, Pascal VOC or YOLO, each side in its own format
    r.errors[:3]                   # what is wrong where: missed, extra, class or loose, with picture and box, worst first
    r.passes(recall=.98, precision=.98, iou=.9)

The simulator knows the truth, so a team that labels simulated pictures can be measured without anybody labelling them twice. Also here: `masks` (semantic pictures), `lanes` (as TuSimple counts, and as CULane does), `tracks` (MOTA, IDF1),
`maps` (vector maps, average precision by Chamfer distance), and `spoil`, which makes the mistakes that people make, to test a checking process."""
import glob, json, math, os
from collections import Counter, defaultdict
import numpy as np

LEVELS = tuple(np.round(np.arange(.5, 1., .05), 2))

# ---- reading boxes
def load(path):
    """Boxes of a file or folder as {picture: [dict(cls, box (left, top, right, bottom), id, score)]}. Pictures are called by their file name without folder and ending. COCO (labels, or results with `images` beside them), OpenLABEL, Pascal VOC (folder of .xml), YOLO (folder of a dataset with data.yaml or .txt files)."""
    if isinstance(path, dict): return path
    stem = lambda f: os.path.splitext(os.path.basename(f.replace("\\", "/")))[0]
    if os.path.isdir(path):
        if glob.glob(os.path.join(path, "*.yaml")): return _yolo(path, stem)
        if glob.glob(os.path.join(path, "annotations", "instances_*.json")): path = os.path.join(path, "annotations")
        xml = glob.glob(os.path.join(path, "**", "*.xml"), recursive=True); js = glob.glob(os.path.join(path, "**", "*.json"), recursive=True)
        if xml:
            import xml.etree.ElementTree as E
            out = {}
            for f in sorted(xml): r = E.parse(f).getroot(); out[stem(f)] = [dict(cls=o.findtext("name"), box=[float(o.find("bndbox").findtext(k)) - (k in ("xmin", "ymin")) for k in ("xmin", "ymin", "xmax", "ymax")], id=None, score=None) for o in r.iter("object")]      # VOC counts pixels from 1
            return out
        if js: out = {}; [out.update(load(f)) for f in sorted(js)]; return out
        return _yolo(path, stem)
    with open(path, encoding="utf8") as f: d = json.load(f)
    if isinstance(d, dict) and "openlabel" in d:
        from .openlabel import Labels
        o = Labels("", data=d["openlabel"]); out = {}
        for i in o.frames:
            files = o.d["frames"][str(i)].get("frame_properties", {}).get("streams", {}); every = o.boxes(i)
            for s in files or {None: None}:
                v = [b for b in every if "box" in b and (s is None or b["system"] in (None, s))]; uri = (files.get(s) or {}).get("uri") if s else None
                if v or o.d.get("streams", {}).get(s, {}).get("type") == "camera": out[stem(uri) if uri else f"{o.d['metadata'].get('name', '')}_{i:06d}" + (f"_{s}" if s else "")] = [dict(cls=b["cls"], box=b["box"], id=b["name"], score=None) for b in v]
        return out
    if not isinstance(d, dict) or "images" not in d: raise ValueError(f"{path}: not a format known here. COCO results need the list of images: load_results(path, truth)")
    names = {c["id"]: c["name"] for c in d["categories"]}; out = {i["id"]: (stem(i["file_name"]), []) for i in d["images"]}
    for a in d["annotations"]: x, y, w, h = a["bbox"]; out[a["image_id"]][1].append(dict(cls=names[a["category_id"]], box=[x, y, x + w, y + h], id=a.get("track_id", a["id"]), score=a.get("score")))
    return dict(out.values())
def load_results(path, truth):
    """The list a COCO detector writes, with the pictures and names of the file it was tested on."""
    with open(truth, encoding="utf8") as f: d = json.load(f)
    with open(path, encoding="utf8") as f: r = json.load(f)
    names = {c["id"]: c["name"] for c in d["categories"]}; out = {i["id"]: (os.path.splitext(os.path.basename(i["file_name"]))[0], []) for i in d["images"]}
    for a in r: x, y, w, h = a["bbox"]; out[a["image_id"]][1].append(dict(cls=names[a["category_id"]], box=[x, y, x + w, y + h], id=None, score=a.get("score")))
    return dict(out.values())
def _yolo(path, stem):
    from PIL import Image
    y = next(iter(glob.glob(os.path.join(path, "*.yaml"))), None)
    if not y: raise ValueError(f"{path}: no labels found (.json, .xml, or YOLO with its .yaml)")
    names, on = {}, False
    for l in open(y, encoding="utf8"):
        if l.startswith("names"):
            on = True
            if "[" in l: names = {i: n.strip(" '\"\n") for i, n in enumerate(l[l.index("[") + 1:l.rindex("]")].split(","))}; break
        elif on and ":" in l and l[0] in " \t": k, v = l.split(":", 1); names[int(k)] = v.strip(" '\"\n")
        elif on and l.strip().startswith("-"): names[len(names)] = l.strip()[1:].strip(" '\"")
        elif on and l.strip(): break
    out = {}
    for f in sorted(glob.glob(os.path.join(path, "images", "**", "*.*"), recursive=True)):
        W, H = Image.open(f).size; t = os.path.splitext(os.path.join(path, "labels", os.path.relpath(f, os.path.join(path, "images"))))[0] + ".txt"; rows = []
        for l in open(t, encoding="utf8") if os.path.exists(t) else ():
            v = l.split()
            if len(v) < 5: continue
            q = np.array(v[1:], float)
            if len(q) > 6: p = q.reshape(-1, 2) * [W, H]; box = [*p.min(0), *p.max(0)]
            else: x, y_, w, h = q[:4] * [W, H, W, H]; box = [x - w / 2, y_ - h / 2, x + w / 2, y_ + h / 2]
            rows.append(dict(cls=names.get(int(v[0]), v[0]), box=[float(b) for b in box], id=None, score=float(q[4]) if len(q) == 5 else None))
        out[stem(f)] = rows
    return out

# ---- matching
def iou(a, b):
    """Overlap of every box of `a` with every box of `b`."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4); w = np.clip(np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]), 0, None).prod(-1); s = lambda q: np.clip(q[:, 2:] - q[:, :2], 0, None).prod(1); return w / np.maximum(s(a)[:, None] + s(b)[None] - w, 1e-9)
def assign(cost):
    """Rows to columns with the least cost in all (Hungarian method): pairs (row, column)."""
    c = np.asarray(cost, float)
    if not c.size: return []
    if c.shape[0] > c.shape[1]: return sorted((b, a) for a, b in assign(c.T))
    n, m = c.shape; u, v, p, way = np.zeros(n + 1), np.zeros(m + 1), np.zeros(m + 1, int), np.zeros(m + 1, int)
    for i in range(1, n + 1):
        p[0] = i; j = 0; least = np.full(m + 1, np.inf); used = np.zeros(m + 1, bool)
        while True:
            used[j] = True; k = p[j]; r = c[k - 1] - u[k] - v[1:]; better = ~used[1:] & (r < least[1:]); least[1:][better] = r[better]; way[1:][better] = j; q = np.where(used, np.inf, least); j1 = int(q.argmin()); d = q[j1]; u[p[used]] += d; v[used] -= d; least[~used] -= d; j = j1
            if p[j] == 0: break
        while j: p[j] = p[way[j]]; j = way[j]
    return sorted((int(p[j]) - 1, j - 1) for j in range(1, m + 1) if p[j])
def _pairs(o, least): return [(i, j) for i, j in assign(np.where(o >= least, 1 - o, 10.)) if o[i, j] >= least]
def _ap(score, hit, n):
    """Average precision as COCO counts it, at 101 places."""
    if not n: return math.nan
    k = np.argsort(-np.asarray(score, float), kind="mergesort"); tp = np.cumsum(np.asarray(hit, float)[k]); r = tp / n; p = tp / np.arange(1, len(tp) + 1); p = np.maximum.accumulate(p[::-1])[::-1] if len(p) else p; at = np.searchsorted(r, np.linspace(0, 1, 101), side="left"); return float(np.append(p, 0.)[np.minimum(at, len(p))].mean())

class Report:
    """`classes`: one row for each class and "all"; `errors`: every mistake, worst first; `confusion`: how often a thing of one class was called another; `map50` and `map` (.5 to .95), if the labels have scores."""
    def __init__(self, classes, errors, confusion, pictures, least): self.classes, self.errors, self.confusion, self.pictures, self.least = classes, errors, confusion, pictures, least
    def __getattr__(self, n):
        if n.startswith("_") or n not in self.classes["all"]: raise AttributeError(n)
        return self.classes["all"][n]
    def passes(self, **least):
        """Whether everything is at least this good, for example recall=.98, precision=.98, iou=.9."""
        bad = [k for k in least if k not in self.classes["all"]]
        if bad: raise ValueError(f"unknown measure {bad[0]!r}; choose from {tuple(self.classes['all'])}")
        return all(self.classes["all"][k] >= v for k, v in least.items())
    def worst(self, n=10): """Pictures with the most mistakes."""; return Counter(e["picture"] for e in self.errors).most_common(n)
    def __repr__(self):
        f = lambda v: "" if v is None or v != v else f"{v:.3f}" if isinstance(v, float) else str(v); keys = ["truth", "labels", "found", "missed", "extra", "wrong_class", "recall", "precision", "iou", "offset"] + (["ap50", "ap"] if self.classes["all"].get("ap50") is not None else []); rows = [["class", *keys]] + [[k, *(f(v.get(q)) for q in keys)] for k, v in self.classes.items()]; w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
        return "\n".join("  ".join(c.ljust(w[i]) if i == 0 else c.rjust(w[i]) for i, c in enumerate(r)) for r in rows) + f"\n{self.pictures} pictures, a label counts from an overlap of {self.least}; offset: pixels between edges, median"
    def save(self, path):
        with open(path, "w", encoding="utf8") as f: json.dump(dict(classes=self.classes, errors=self.errors, confusion=[[*k, v] for k, v in self.confusion.items()], pictures=self.pictures, least_overlap=self.least), f, indent=1, default=lambda o: o.item())
        return path
    def draw(self, images, folder, most=50):
        """The pictures with mistakes, worst first, with what is missed (red), extra (blue), of the wrong class (magenta) or loose (yellow)."""
        from PIL import Image, ImageDraw
        os.makedirs(folder, exist_ok=True); where = {os.path.splitext(os.path.basename(f))[0]: f for f in glob.glob(os.path.join(images, "**", "*.*"), recursive=True)}; by = defaultdict(list); [by[e["picture"]].append(e) for e in self.errors]; out = []; color = dict(missed="red", extra="deepskyblue", wrong_class="magenta", loose="yellow")
        for n, _ in self.worst(most):
            if n not in where: continue
            im = Image.open(where[n]).convert("RGB"); d = ImageDraw.Draw(im)
            for e in by[n]:
                d.rectangle(e["box"], outline=color[e["what"]], width=2); d.text((e["box"][0] + 3, e["box"][1] + 2), f"{e['what'].replace('_', ' ')}: {e['cls']}", fill=color[e["what"]])
                if e["what"] == "loose": d.rectangle(e["label"], outline="white", width=1)
            im.save(os.path.join(folder, n + ".jpg"), quality=92); out.append(os.path.join(folder, n + ".jpg"))
        return out
def compare(truth, labels, least=.5, loose=.8, classes=None, rename=None):
    """How good `labels` are, a Report. `least`: overlap from which a label counts as this thing. `loose`: found, but overlapping less than this, is reported as an error too. `classes`: only these. `rename`: names in the labels as the truth calls them."""
    T, L = load(truth), load(labels); rename = rename or {}; L = {k: [dict(b, cls=rename.get(b["cls"], b["cls"])) for b in v] for k, v in L.items()}
    if not set(T) & set(L) and T: raise ValueError(f"the two have no picture in common, for example {next(iter(T))!r} and {next(iter(L), None)!r}")
    odd = set(L) - set(T); names = sorted({b["cls"] for v in (*T.values(), *(L[k] for k in L if k in T)) for b in v} & set(classes) if classes else {b["cls"] for v in (*T.values(), *(L[k] for k in L if k in T)) for b in v}); n = {c: Counter() for c in names}; close = defaultdict(list); off = defaultdict(list); errors = []; confusion = Counter(); scored = any(b.get("score") is not None for v in L.values() for b in v); hits = {(c, q): ([], []) for c in names for q in LEVELS}
    for pic, t in T.items():
        t = [b for b in t if b["cls"] in n]; l = [b for b in L.get(pic, ()) if b["cls"] in n]; o = iou([b["box"] for b in t], [b["box"] for b in l]); same = np.array([[a["cls"] == b["cls"] for b in l] for a in t], bool).reshape(o.shape); got = _pairs(o * same, least); ti, li = {i for i, _ in got}, {j for _, j in got}
        for b in t: n[b["cls"]]["truth"] += 1
        for b in l: n[b["cls"]]["labels"] += 1
        for i, j in got:
            c = t[i]["cls"]; n[c]["found"] += 1; close[c].append(o[i, j]); d = np.array(l[j]["box"]) - t[i]["box"]; off[c].append(np.abs(d).max())
            if o[i, j] < loose: errors.append(dict(picture=pic, what="loose", cls=c, box=t[i]["box"], label=l[j]["box"], overlap=round(float(o[i, j]), 3), id=t[i]["id"]))
        rest_t, rest_l = [i for i in range(len(t)) if i not in ti], [j for j in range(len(l)) if j not in li]; mixed = _pairs(o[np.ix_(rest_t, rest_l)], least)
        for a, b in mixed: i, j = rest_t[a], rest_l[b]; n[t[i]["cls"]]["wrong_class"] += 1; confusion[t[i]["cls"], l[j]["cls"]] += 1; errors.append(dict(picture=pic, what="wrong_class", cls=t[i]["cls"], called=l[j]["cls"], box=t[i]["box"], label=l[j]["box"], overlap=round(float(o[i, j]), 3), id=t[i]["id"]))
        a_, b_ = {rest_t[a] for a, _ in mixed}, {rest_l[b] for _, b in mixed}
        for i in rest_t:
            if i not in a_: n[t[i]["cls"]]["missed"] += 1; errors.append(dict(picture=pic, what="missed", cls=t[i]["cls"], box=t[i]["box"], overlap=0., id=t[i]["id"]))
        for j in rest_l:
            if j not in b_: n[l[j]["cls"]]["extra"] += 1; errors.append(dict(picture=pic, what="extra", cls=l[j]["cls"], box=l[j]["box"], overlap=0., id=l[j]["id"]))
        if scored:
            for c in names:
                ii = [i for i, b in enumerate(t) if b["cls"] == c]; jj = sorted((j for j, b in enumerate(l) if b["cls"] == c), key=lambda j: -(l[j]["score"] or 0))[:100]; q = o[np.ix_(ii, jj)] if ii and jj else np.zeros((len(ii), len(jj)))
                for lv in LEVELS:
                    free = np.ones(len(ii), bool)
                    for b, j in enumerate(jj):
                        v = np.where(free, q[:, b], -1) if len(ii) else np.zeros(0); k = len(v) - 1 - int(v[::-1].argmax()) if len(v) else -1; ok = k >= 0 and v[k] >= lv - 1e-10
                        if ok: free[k] = False
                        hits[c, lv][0].append(l[j]["score"] or 0); hits[c, lv][1].append(ok)
    def row(v, c=None):
        r = dict(truth=v["truth"], labels=v["labels"], found=v["found"], missed=v["missed"], extra=v["extra"], wrong_class=v["wrong_class"]); r["recall"] = v["found"] / v["truth"] if v["truth"] else math.nan; r["precision"] = v["found"] / v["labels"] if v["labels"] else math.nan; r["iou"], r["offset"] = (float(np.mean(sum((close[k] for k in ([c] if c else names)), []) or [math.nan])), float(np.median(sum((off[k] for k in ([c] if c else names)), []) or [math.nan]))); return r
    out = {c: row(n[c], c) for c in names}; out["all"] = row(sum(n.values(), Counter()))
    if scored:
        for c in names: a = [_ap(*hits[c, q], n[c]["truth"]) for q in LEVELS]; out[c]["ap50"], out[c]["ap"] = a[0], float(np.mean(a))
        for k in ("ap50", "ap"): v = [out[c][k] for c in names if out[c][k] == out[c][k]]; out["all"][k] = float(np.mean(v)) if v else math.nan
    rank = dict(missed=0, wrong_class=1, extra=2, loose=3); area = lambda b: (b[2] - b[0]) * (b[3] - b[1]); errors.sort(key=lambda e: (rank[e["what"]], e["overlap"], -area(e["box"]))); r = Report(out, errors, confusion, len(T), least); r.unknown = sorted(odd); return r

def spoil(labels, seed=0, miss=.04, extra=.02, wrong=.02, shift=1.5, loose=.03):
    """Labels with the mistakes people make: things overlooked (small ones more often), boxes round nothing, wrong classes, edges some pixels off, and now and then a sloppy box. Same form as `load` gives."""
    r = np.random.default_rng(seed); every = sorted({b["cls"] for v in load(labels).values() for b in v}); out = {}
    for pic, v in load(labels).items():
        q = out[pic] = []
        for b in v:
            x0, y0, x1, y1 = b["box"]; side = math.sqrt(max((x1 - x0) * (y1 - y0), 1.))
            if r.random() < miss * min(4., max(.4, 60 / side)): continue
            s = shift + (side * .2 if r.random() < loose else 0.); e = r.normal(0, s, 4); box = [x0 + e[0], y0 + e[1], max(x1 + e[2], x0 + e[0] + 1), max(y1 + e[3], y0 + e[1] + 1)]; q.append(dict(b, box=[float(k) for k in box], cls=str(r.choice([c for c in every if c != b["cls"]])) if len(every) > 1 and r.random() < wrong else b["cls"]))
            if r.random() < extra: dx = float(r.choice([-1, 1])) * (x1 - x0) * 1.5; q.append(dict(b, id=None, box=[x0 + dx, y0, x1 + dx, y1]))
    return out

# ---- pictures of classes
def masks(truth, labels, ignore=255, classes=None):
    """Class pictures against the true ones: two arrays, or two folders with files of the same name. A dict: `iou` of each number, `miou`, `accuracy`, `confusion` (truth down, labels across)."""
    if isinstance(truth, str):
        from PIL import Image
        f = {os.path.relpath(p, truth): p for p in glob.glob(os.path.join(truth, "**", "*.png"), recursive=True)}; both = [k for k in sorted(f) if os.path.exists(os.path.join(labels, k))]
        if not both: raise ValueError("the two folders have no .png of the same name")
        pairs = ((np.array(Image.open(f[k])), np.array(Image.open(os.path.join(labels, k)))) for k in both)
    else: pairs = [(np.asarray(truth), np.asarray(labels))]
    c = np.zeros((256, 256), np.int64)
    for a, b in pairs:
        if a.shape != b.shape: raise ValueError(f"sizes differ: {a.shape} and {b.shape}")
        ok = a != ignore; c += np.bincount(a[ok].astype(np.int64) * 256 + b[ok], minlength=65536).reshape(256, 256)
    n = c.sum(1) + c.sum(0) - np.diag(c); use = [k for k in range(256) if n[k] and (c[k].sum() or c[:, k].sum()) and k != ignore and (classes is None or k in classes)]; v = {k: float(c[k, k] / n[k]) for k in use}; there = [v[k] for k in use if c[k].sum()]
    return dict(iou=v, miou=float(np.mean(there)) if there else math.nan, accuracy=float(np.diag(c).sum() / max(c.sum(), 1)), confusion=c)

# ---- lanes
def lanes(truth, labels, size=(1280, 720), rule="tusimple"):
    """Lines of lanes, for one picture or for a list of pictures; each picture is a list of lines, each line a list of (x, y). `rule`: "tusimple" (accuracy, fp, fn: at every tenth row within 20 pixels across the line) or "culane" (precision, recall, f1: drawn 30 pixels wide, overlap from one half)."""
    if truth and np.ndim(truth[0]) == 2 and len(truth[0]) and np.ndim(truth[0][0]) == 1 and np.ndim(truth[0][0][0]) == 0: truth, labels = [truth], [labels]
    if len(truth) != len(labels): raise ValueError("there are not as many pictures with labels as with truth")
    from .roads import across
    if rule == "tusimple":
        rows = np.arange(160 / 720 * size[1], size[1], 10 / 720 * size[1]).round(); at = lambda l: across(np.asarray(l, float), rows); acc = []; fp = []; fn = []; lim = 20 / 1280 * size[0]
        for t, l in zip(truth, labels):
            T = [at(q) for q in t]; L = [at(q) for q in l]; T = [q for q in T if np.isfinite(q).sum() > 1]; L = [q for q in L if np.isfinite(q).any()]; best = []; good = 0
            for q in T:
                ok = np.isfinite(q); lean = np.polyfit(rows[ok], q[ok], 1)[0]; wide = lim * math.sqrt(1 + lean * lean); s = [np.where(np.isnan(p) & ~ok, True, np.abs(np.where(np.isnan(p), -1e5, p) - np.where(ok, q, -2e5)) < wide).mean() for p in L]; m = max(s, default=0.); best.append(m); good += m >= .85
            miss = len(T) - good; k = min(4, len(T))
            if len(T) > 4: miss = max(miss - 1, 0); best = sorted(best)[1:]                    # with five lines one may be missing
            acc.append(sum(best) / max(k, 1) if T else float(not L)); fp.append((len(L) - good) / len(L) if L else 0.); fn.append(miss / max(k, 1) if T else 0.)
        return dict(accuracy=float(np.mean(acc)), fp=float(np.mean(fp)), fn=float(np.mean(fn)))
    if rule != "culane": raise ValueError("rule is 'tusimple' or 'culane'")
    from PIL import Image, ImageDraw
    k = min(1., 820 / size[0]); W, H = round(size[0] * k), round(size[1] * k); wide = max(1, round(30 * k * size[0] / 1640))
    def paint(l): im = Image.new("1", (W, H)); ImageDraw.Draw(im).line([(x * k, y * k) for x, y in l], fill=1, width=wide, joint="curve"); return np.array(im).reshape(-1)
    hit = nt = nl = 0
    for t, l in zip(truth, labels):
        T, L = [paint(q) for q in t if len(q) > 1], [paint(q) for q in l if len(q) > 1]; nt += len(T); nl += len(L); o = np.array([[(a & b).sum() / max((a | b).sum(), 1) for b in L] for a in T]).reshape(len(T), len(L)); hit += len(_pairs(o, .5))
    p, r = hit / nl if nl else math.nan, hit / nt if nt else math.nan; return dict(precision=p, recall=r, f1=2 * p * r / (p + r) if hit else 0.)

# ---- tracks
def tracks(truth, labels, least=.5):
    """Whether everybody keeps the number. Both are {frame: [(number, box)]} or MOTChallenge files (gt.txt, results). A dict: mota, idf1, switches, missed, extra, truth."""
    def rd(p):
        if not isinstance(p, str): return p
        out = defaultdict(list)
        for l in open(p):
            v = l.replace(",", " ").split()
            if len(v) >= 6 and not (len(v) == 9 and float(v[6]) == 0): x, y, w, h = map(float, v[2:6]); out[int(float(v[0]))].append((int(float(v[1])), [x, y, x + w, y + h]))
        return out
    T, L = rd(truth), rd(labels); last = {}; sw = miss = extra = n = m = 0; both = Counter(); nt, nl = Counter(), Counter()
    for f in sorted(set(T) | set(L)):
        t, l = T.get(f, []), L.get(f, []); n += len(t); m += len(l); nt.update(i for i, _ in t); nl.update(i for i, _ in l); o = iou([b for _, b in t], [b for _, b in l]); [both.update([(t[i][0], l[j][0])]) for i, j in zip(*np.nonzero(o >= least))]; got = []; ti = {k: i for i, (k, _) in enumerate(t)}; li = {k: j for j, (k, _) in enumerate(l)}
        for a, b in last.items():                                                               # who was followed stays followed as long as it fits
            if a in ti and b in li and o[ti[a], li[b]] >= least and li[b] not in {j for _, j in got}: got.append((ti[a], li[b]))
        a, b = [i for i in range(len(t)) if i not in {i for i, _ in got}], [j for j in range(len(l)) if j not in {j for _, j in got}]; got += [(a[i], b[j]) for i, j in _pairs(o[np.ix_(a, b)], least)]; miss += len(t) - len(got); extra += len(l) - len(got)
        for i, j in got:
            if t[i][0] in last and last[t[i][0]] != l[j][0]: sw += 1
            last[t[i][0]] = l[j][0]
    A, B = list(nt), list(nl); c = np.zeros((len(A), len(B)))
    for (a, b), k in both.items(): c[A.index(a), B.index(b)] = k
    same = sum(c[i, j] for i, j in assign(-c)) if c.size else 0; return dict(mota=1 - (miss + extra + sw) / n if n else math.nan, idf1=float(2 * same / (n + m)) if n + m else math.nan, switches=sw, missed=miss, extra=extra, truth=n)

# ---- vector maps
def chamfer(a, b, n=100):
    """Mean distance between two lines in metres, both ways."""
    from .roads import resample
    a, b = (resample(np.asarray(q, float), n) for q in (a, b)); k = min(a.shape[1], b.shape[1]); d = np.linalg.norm(a[:, None, :k] - b[None, :, :k], axis=2); return float((d.min(1).mean() + d.min(0).mean()) / 2)
def maps(truth, labels, levels=(.5, 1., 1.5)):
    """Vector maps: lists of dict(cls, points[, score]) of one frame, or a list of such lists. Average precision for each class at these distances, as papers on map learning count it, and how far lines that were found are off."""
    if truth and isinstance(truth[0], dict): truth, labels = [truth], [labels]
    names = sorted({q["cls"] for f in truth for q in f} | {q["cls"] for f in labels for q in f}); out = {}
    for c in names:
        n = 0; rows = {v: ([], []) for v in levels}; off = []
        for t, l in zip(truth, labels):
            t, l = [q for q in t if q["cls"] == c], sorted((q for q in l if q["cls"] == c), key=lambda q: -q.get("score", 1.)); n += len(t); d = np.array([[chamfer(a["points"], b["points"]) for b in l] for a in t]).reshape(len(t), len(l))
            for v in levels:
                free = np.ones(len(t), bool)
                for j, q in enumerate(l):
                    e = np.where(free, d[:, j], np.inf) if len(t) else np.full(1, np.inf); i = int(e.argmin()); ok = bool(e[i] < v)
                    if ok:
                        free[i] = False
                        if v == max(levels): off.append(float(e[i]))
                    rows[v][0].append(q.get("score", 1.)); rows[v][1].append(ok)
        a = {v: _ap(*rows[v], n) for v in levels}; out[c] = dict(truth=n, labels=len(rows[levels[0]][0]), found=int(sum(rows[max(levels)][1])), ap={str(k): v for k, v in a.items()}, map=float(np.mean(list(a.values()))), offset=float(np.mean(off)) if off else math.nan)
    v = [r["map"] for r in out.values() if r["truth"]]; return dict(classes=out, map=float(np.mean(v)) if v else math.nan)

def main(argv=None):
    import argparse, sys
    p = argparse.ArgumentParser(prog="python -m streetloom.quality", description="Checks labels against the truth."); p.add_argument("truth"); p.add_argument("labels"); p.add_argument("--least", type=float, default=.5, help="overlap from which a label counts"); p.add_argument("--rename", action="append", default=[], metavar="THEIRS=OURS"); p.add_argument("--save", help="a .json with every mistake"); p.add_argument("--images", help="folder of the pictures"); p.add_argument("--draw", help="folder for the pictures with mistakes drawn in"); p.add_argument("--recall", type=float); p.add_argument("--precision", type=float); p.add_argument("--iou", type=float); a = p.parse_args(argv); r = compare(a.truth, a.labels, a.least, rename=dict(q.split("=", 1) for q in a.rename)); print(r)
    if a.save: r.save(a.save)
    if a.draw: print(f"{len(r.draw(a.images or os.path.dirname(a.truth), a.draw))} pictures in {a.draw}")
    want = {k: getattr(a, k) for k in ("recall", "precision", "iou") if getattr(a, k) is not None}
    if want: ok = r.passes(**want); print("passed" if ok else "not good enough"); sys.exit(0 if ok else 1)
if __name__ == "__main__": main()
