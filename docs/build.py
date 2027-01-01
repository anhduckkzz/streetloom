"""Builds the website and the documentation into docs/site: python docs/build.py [--base https://example.com]
The website is https://anhduckkzz.github.io/streetloom, the branch gh-pages holds what this makes.
Needs Markdown and Pygments. Plain files come out, which any web server can hand out and which also open from the disk.

Pages are Markdown in docs/pages, in the order of NAV, with a head of `title:` and `description:`. Besides ordinary Markdown there are blocks:
    ::: note | tip | warning      a box                 ::: steps      its ### headings become numbered steps
    ::: tabs   == Title           tabs                  ::: cards      each line: - [Title](page) text
    ::: auto NAME                 something generated from the source, see AUTO
Code fences take a title: ```python title="train.py"
"""
import argparse, ast, html, inspect, json, os, re, shutil, sys
import markdown
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); OUT = os.path.join(HERE, "site"); sys.path.insert(0, os.path.join(ROOT, "python"))
NAV = [("Get started", ["introduction", "installation", "quickstart", "concepts", "platforms", "troubleshooting"]),
       ("Connect", ["python", "agents", "mcp", "http-api", "cli", "configuration", "remote", "plugins"]),
       ("Sensors", ["cameras", "lidar-radar", "vehicle-sensors", "rigs", "voxels", "neural-rendering", "control-signals"]),
       ("World", ["maps", "traffic", "scenarios", "weather", "driving", "what-if"]),
       ("Drivers", ["reinforcement-learning", "tasks", "find-failures", "recording", "performance"]),
       ("Data and labels", ["datasets", "labels", "hard-cases", "check-labels", "hd-maps", "motion", "standards"]),
       ("Networks", ["models", "pytorch", "mmdetection3d", "model-formats"]),
       ("Reference", ["api", "observations", "settings", "protocol", "live-window", "limits", "changelog", "license"])]
REPO = "https://github.com/anhduckkzz/streetloom"; SITE = "https://anhduckkzz.github.io/streetloom"
esc = html.escape

# ---- generated parts
def _doc(o): return inspect.cleandoc(o.__doc__ or "")
def _ticks(t): return re.sub(r"`([^`]+)`", lambda m: f"<code>{m[1]}</code>", esc(t, quote=False))
def _sig(name, f):
    try: s = str(inspect.signature(f))
    except (TypeError, ValueError): return name
    s = re.sub(r"\(self(, )?", "(", s, count=1); s = re.sub(r"<function (\w+)[^>]*>", r"\1", s); return name + s
def _entry(name, f, ident): return f'<section class="entry" id="{ident}"><h3><a class="anchor" href="#{ident}" aria-label="Link to {esc(name)}"></a><code>{esc(name)}</code></h3>{code("python", _sig(name, f)) if callable(f) else ""}{_prose(_doc(f))}</section>'
def _prose(t):
    """A docstring: indented parts are code, the rest runs on."""
    out = []; block = []
    def flush():
        if block: out.append(code("python", inspect.cleandoc("\n" + "\n".join(block)).strip("\n"))); block.clear()
    text = []
    def say():
        if text: out.append(f"<p>{_ticks(' '.join(text))}</p>"); text.clear()
    for l in t.split("\n"):
        if l.startswith("    ") and not (text and not text[-1].endswith((":", "."))): say(); block.append(l)
        elif not l.strip(): (block.append("") if block else say())
        else: flush(); text.append(l.strip())
    say(); flush(); return "".join(out)
def auto_settings():
    import streetloom
    from streetloom import Env
    t = _doc(Env); params = {n: p.default for n, p in inspect.signature(Env.__init__).parameters.items() if n != "self"}; said = {}
    for m in re.finditer(r"`(\w+)`(?:, `\w+`)*: (.*?)(?= `\w+`: |\Z)", " ".join(t.split()), re.S):
        if m[1] in params and m[1] not in said: said[m[1]] = m[2]
    more = json.load(open(os.path.join(HERE, "theme", "settings.json"), encoding="utf8")); rows = []
    for n, d in params.items(): rows.append(f'<tr id="set-{n}"><td><code>{n}</code></td><td><code>{esc(repr(d))}</code></td><td>{_ticks(more.get(n) or said.get(n) or "")}</td></tr>')
    lost = [n for n in params if not (more.get(n) or said.get(n))]
    if lost: raise SystemExit(f"no description for the settings {lost}: add them to docs/theme/settings.json")
    return f'<div class="table"><table><thead><tr><th>Setting</th><th>Default</th><th>What it does</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
def auto_api():
    import streetloom
    from streetloom import assets, branching, config, control, cameras, dataset, models, neural, osm, plugins, remote, replay, scenario, torch_data, voxel, rigs, hard, quality, sensors, hdmap, roads, pointmap, motion, openscenario, openlabel
    import importlib; finder = importlib.import_module("streetloom.search")
    parts = [("streetloom", "The environment", [("make", streetloom.make)] + [(f"Env.{n}", getattr(streetloom.Env, n)) for n in ("reset", "step", "fly_to", "look", "set_weather", "set_paint", "worn", "world", "lanes", "save", "restore", "branch", "what_if", "record", "stop_recording", "stats", "close")] + [("connect", remote.connect)]),
             ("streetloom.scenario", "Worlds and actors", [(f"World.{n}", getattr(scenario.World, n)) for n in ("car", "person", "cars", "people", "point", "slippery", "clear", "when")] + [(f"Actor.{n}", getattr(scenario.Actor, n)) for n in ("hide", "release")] + [(f"Car.{n}", getattr(scenario.Car, n)) for n in ("tune", "brake", "go_on", "change_lane", "set_speed", "drive_to", "put", "fall")] + [(f"Person.{n}", getattr(scenario.Person, n)) for n in ("walk", "fall")] + [(f"Ego.{n}", getattr(scenario.Ego, n)) for n in ("place", "drive_to", "set_speed")] + [("pick", scenario.pick), ("Score", scenario.Score)]),
             ("streetloom.branching", "Moments and outcomes", [("Outcome", branching.Outcome), ("Moment", branching.Moment)]),
             ("streetloom.search", "Finding failures", [("search", finder.search), ("Report", finder.Report)] + [(f"Report.{n}", getattr(finder.Report, n)) for n in ("replay", "before", "video", "save", "load")] + [("Failure", finder.Failure)]),
             ("streetloom.dataset", "Datasets", [("Dataset", dataset.Dataset), ("Dataset.step", dataset.Dataset.step), ("Frames", dataset.Frames), ("Frames.find", dataset.Frames.find)]),
             ("streetloom.hard", "Hard cases", [("generate", hard.generate), ("cases", hard.cases), ("Case", hard.Case)]),
             ("streetloom.quality", "Checking labels", [(n, getattr(quality, n)) for n in ("compare", "load", "load_results", "masks", "lanes", "tracks", "maps", "chamfer", "spoil")] + [(f"Report.{n}", getattr(quality.Report, n)) for n in ("passes", "worst", "draw")]),
             ("streetloom.hdmap", "HD maps", [("Map", hdmap.Map)] + [(f"Map.{n}", getattr(hdmap.Map, n)) for n in ("around", "near", "edges", "lights_of", "color", "shows", "save", "load")] + [("topology", hdmap.topology)]),
             ("streetloom.roads", "Lanes and paint in pictures", [(n, getattr(roads, n)) for n in ("mark_image", "lane_image", "drivable", "lane_lines", "detect", "see", "own_lane", "reachable")]),
             ("streetloom.pointmap", "Point cloud maps", [("build", pointmap.build), ("PointMap", pointmap.PointMap)] + [(f"PointMap.{n}", getattr(pointmap.PointMap, n)) for n in ("thin", "save", "top")] + [("Top.save", pointmap.Top.save)]),
             ("streetloom.motion", "Recorded drives", [("record", motion.record), ("save", motion.save), ("Drive", motion.Drive), ("Track", motion.Track), ("Recorder", motion.Recorder)]),
             ("streetloom.openscenario", "OpenSCENARIO", [("load", openscenario.load), ("Scenario", openscenario.Scenario)]),
             ("streetloom.openlabel", "OpenLABEL", [("read", openlabel.read), ("Labels", openlabel.Labels), ("Labels.boxes", openlabel.Labels.boxes)]),
             ("streetloom.torch_data", "PyTorch", [("Files", torch_data.Files), ("Live", torch_data.Live), ("collate", torch_data.collate)]),
             ("streetloom.models", "Networks from files", [("load", models.load), ("export", models.export), ("pictures", models.pictures)]),
             ("streetloom.plugins", "Plugins", [("register", plugins.register), ("unregister", plugins.unregister), ("load", plugins.load), ("names", plugins.names), ("get", plugins.get), ("catalog", plugins.catalog)]),
             ("streetloom.config", "Configuration", [("load", config.load), ("run", config.run), ("Config", config.Config), ("Config.make", config.Config.make)]),
             ("streetloom.remote", "Server", [("Server", remote.Server), ("serve", remote.serve)]),
             ("streetloom.assets", "Files", [("download_city", assets.download_city), ("pack", assets.pack), ("maps", assets.maps), ("home", assets.home)]),
             ("streetloom.neural", "Neural rendering", [("Painter", neural.Painter), ("Painter.__call__", neural.Painter.__call__), ("Painter.forget", neural.Painter.forget), ("download", neural.download)]),
             ("streetloom", "Cameras and guidance", [("project", cameras.project), ("corners", cameras.corners), ("event_list", cameras.event_list), ("edges", control.edges), ("draw_lanes", control.draw_lanes), ("lane_plan", control.lane_plan), ("rig", rigs.rig)]),
             ("streetloom.voxel", "Voxels", [("occ3d", voxel.occ3d), ("centers", voxel.centers), ("seen", voxel.seen)]),
             ("streetloom.sensors", "Motion and position", [(n, getattr(sensors, n)) for n in ("Inertial", "Gnss", "Wheels", "readings")]),
             ("streetloom.osm", "OpenStreetMap", [("convert", osm.convert)]), ("streetloom", "Replay", [("Replay", replay.Replay)])]
    out = []
    for module, title, items in parts:
        out.append(f'<h2 id="{slug(title)}">{esc(title)}</h2><p>In <code>{module}</code>.</p>')
        for n, f in items: f = f.fget if isinstance(f, property) else f; out.append(_entry(n, f, slug(f"{title}-{n}")))
    return "".join(out)
def auto_scenarios():
    from streetloom import scenario as s
    row = lambda f: f"<tr><td><code>{f.__name__}</code></td><td>{_ticks(' '.join(_doc(f).split()))}</td></tr>"
    return "".join(f'<h3 id="{slug(t)}">{t}</h3><div class="table"><table><thead><tr><th>Name</th><th>What happens</th></tr></thead><tbody>{"".join(map(row, v))}</tbody></table></div>' for t, v in (("Surprises", s.SURPRISES), ("Accidents", s.ACCIDENTS)))
def auto_tools():
    """The tools for agents, by group, from the same list that serves them."""
    from streetloom.tools import GROUPS, TOOLS
    def kind(s): k = s.get("type", "any"); k = [x for x in k if x != "null"][0] if isinstance(k, list) else k; return f"list of {kind(s['items'])}" if k == "array" and s.get("items") else k
    def row(t, k, v):
        names = ", ".join(f"<code>{esc(str(x))}</code>" for x in v.get("enum", ()) if x != ""); about = "; ".join(x for x in (_ticks(v.get("description", "")), names and f"one of {names}") if x); given = "needed" if k in t.schema.get("required", ()) else "" if v.get("default") in (None, "") else f"<code>{esc(json.dumps(v.get('default')))}</code>"
        return f"<tr><td><code>{k}</code></td><td>{kind(v)}</td><td>{given}</td><td>{about}</td></tr>"
    def one(t): rows = "".join(row(t, k, v) for k, v in t.schema["properties"].items()); return f'<section class="entry" id="tool-{t.name}"><h3><a class="anchor" href="#tool-{t.name}" aria-label="Link to {t.name}"></a><code>{t.name}</code></h3><p>{_ticks(t.about)}{" Changes nothing." if t.reads else ""}</p>' + (f'<div class="table"><table><thead><tr><th>Argument</th><th>Type</th><th>Unless given</th><th>Meaning</th></tr></thead><tbody>{rows}</tbody></table></div>' if rows else "") + "</section>"
    return "".join(f'<h3 id="group-{g}">{esc(about)}</h3><p>Group <code>{g}</code>.</p>' + "".join(one(t) for t in TOOLS.values() if t.group == g) for g, about in GROUPS.items())
def auto_commands():
    import contextlib, io
    from streetloom import cli
    out = []; os.environ["COLUMNS"] = "92"
    for c in ("doctor", "download", "names", "init", "run", "render", "convert", "map", "motion", "dataset make", "dataset find", "check", "search", "task", "replay", "export", "tools", "call", "api", "mcp", "skills", "serve"):
        b = io.StringIO()
        with contextlib.redirect_stdout(b), contextlib.suppress(SystemExit): cli.main([*c.split(), "--help"])
        t = b.getvalue().replace("python -m streetloom.dataset", "streetloom dataset").strip(); out.append(f'<h3 id="{slug(c)}"><code>streetloom {c}</code></h3>{code("text", t)}')
    return "".join(out)
def _dict(rows, a, b): return f'<div class="table"><table><thead><tr><th>{a}</th><th>{b}</th></tr></thead><tbody>{"".join(f"<tr><td><code>{esc(str(k))}</code></td><td>{esc(str(v))}</td></tr>" for k, v in rows)}</tbody></table></div>'
def auto_lidars():
    from streetloom import LIDARS; return _dict([(k, f"{len(v['angles']) if v.get('angles') else v['beams']} beams x {v['steps']}, {v.get('fov', 360):.0f}° round, {v['range']:.0f} m") for k, v in LIDARS.items()], "Name", "Layout")
def auto_kinds():
    from streetloom.plugins import KINDS; return _dict(KINDS.items(), "Kind", "What it is")
def auto_config():
    from streetloom.config import EXAMPLE; return code("toml", EXAMPLE, "run.toml")
def auto_protocol():
    from streetloom.remote import PROTOCOL; return code("text", PROTOCOL)
def auto_tasks():
    from streetloom.tasks import TASKS; return f'<div class="table"><table><thead><tr><th>Name</th><th>Goal</th><th>Seconds</th></tr></thead><tbody>{"".join(f"<tr><td><code>{k}</code></td><td>{_ticks(t.about)}</td><td>{t.seconds:.0f}</td></tr>" for k, t in TASKS.items())}</tbody></table></div>'
def auto_names():
    from streetloom.plugins import catalog; return _dict([(k, ", ".join(v)) for k, v in catalog().items()], "Kind", "Names")
AUTO = {k[5:]: v for k, v in list(globals().items()) if k.startswith("auto_")}

# ---- Markdown
def slug(t): return re.sub(r"[^a-z0-9]+", "-", re.sub(r"<[^>]+>|`", "", t).lower()).strip("-")
_FMT = HtmlFormatter(nowrap=True)
def code(lang, text, title=None):
    text = text.strip("\n")
    try: body = highlight(text, get_lexer_by_name({"sh": "bash", "text": "text"}.get(lang, lang or "text")), _FMT)
    except Exception: body = esc(text)
    return f'<figure class="code">{f"<figcaption>{esc(title)}</figcaption>" if title else ""}<button class="copy" type="button">Copy</button><pre tabindex="0"><code>{body.rstrip()}</code></pre></figure>'
class Page:
    def __init__(self, name):
        raw = open(os.path.join(HERE, "pages", name + ".md"), encoding="utf8").read(); head, _, body = raw.partition("\n\n"); self.name = name; self.head = dict(l.split(": ", 1) for l in head.splitlines()); self.raw = body; self.kept = []; self.html = self.finish(self.render(body)); self.toc = [(int(a), i, re.sub(r"<[^>]+>", "", t).strip()) for a, i, t in re.findall(r'<h([23]) id="([^"]+)">(.*?)</h\1>', self.html)]
        self.toc += [] if "auto api" not in body else []
    def keep(self, h): self.kept.append(h); return f"\n\n<div data-kept=\"{len(self.kept) - 1}\"></div>\n\n"
    def finish(self, h):
        while "data-kept" in h: h = re.sub(r'<div data-kept="(\d+)"></div>', lambda m: self.kept[int(m[1])], h)
        return h
    def render(self, text):
        out = []; lines = text.split("\n"); i = 0
        while i < len(lines):
            l = lines[i]; m = re.match(r"```(\w*)(.*)$", l); b = re.match(r"::: (\w+) ?(.*)$", l)
            if m:
                j = next(k for k in range(i + 1, len(lines)) if lines[k].startswith("```")); t = re.search(r'title="([^"]+)"', m[2]); out.append(self.keep(code(m[1], "\n".join(lines[i + 1:j]), t and t[1]))); i = j + 1
            elif b and b[1] == "auto": out.append(self.keep(AUTO[b[2].strip()]())); i += 1
            elif b:
                depth = 1; j = i + 1; fenced = False
                while depth:
                    if lines[j].startswith("```"): fenced = not fenced
                    if not fenced: depth += 1 if re.match(r"::: (?!auto)\w", lines[j]) else -1 if lines[j].strip() == ":::" else 0
                    j += 1
                out.append(self.keep(self.block(b[1], "\n".join(lines[i + 1:j - 1])))); i = j
            else: out.append(l); i += 1
        h = markdown.markdown("\n".join(out), extensions=["tables", "attr_list", "md_in_html", "sane_lists"]); h = re.sub(r"<h([23])>(.*?)</h\1>", lambda m: f'<h{m[1]} id="{slug(m[2])}">{m[2]}</h{m[1]}>', h); h = h.replace("<table>", '<div class="table"><table>').replace("</table>", "</table></div>")
        h = re.sub(r'<p>(<img [^>]*alt="([^"]*)"[^>]*>)</p>', r'<figure class="shot">\1<figcaption>\2</figcaption></figure>', h); return re.sub(r'(href|src)="([^"]+)"', self.link, h)
    def link(self, m):
        a, t = m[1], m[2]
        if a == "src": return f'src="../assets/img/{t}"' + (' loading="lazy"' if a == "src" else "")
        if re.match(r"[a-z]+:|#|\.\./", t): return f'{a}="{t}"' + (' rel="noopener"' if t.startswith("http") else "")
        p, _, h = t.partition("#")
        if p not in ALL: raise SystemExit(f"{self.name}: there is no page {p}")
        LINKS.append((self.name, p, h)); return f'href="{p}.html{"#" + h if h else ""}"'
    def block(self, kind, text):
        if kind in ("note", "tip", "warning"): return f'<aside class="box {kind}"><strong>{kind.title()}</strong><div>{self.render(text)}</div></aside>'
        if kind == "steps": return f'<div class="steps">' + "".join(f'<section>{self.render(p)}</section>' for p in re.split(r"(?m)^(?=### )", text) if p.strip()) + "</div>"
        if kind == "cards": return '<div class="cards">' + "".join(f'<a href="{t}.html"><b>{esc(n)}</b><span>{_ticks(d)}</span></a>' for n, t, d in re.findall(r"- \[(.+?)\]\((.+?)\) (.+)", text)) + "</div>"
        if kind == "tabs":
            parts = re.split(r"(?m)^== (.+)$", text)[1:]; names, bodies = parts[::2], parts[1::2]; k = f"t{len(self.kept)}{abs(hash(text)) % 9999}" if False else f"t{self.name}{len(self.kept)}"
            return f'<div class="tabs"><div role="tablist">' + "".join(f'<button role="tab" type="button" id="{k}-{i}" aria-controls="{k}p{i}" aria-selected="{"true" if not i else "false"}"{"" if not i else " tabindex=-1"}>{esc(n)}</button>' for i, n in enumerate(names)) + "</div>" + "".join(f'<div role="tabpanel" id="{k}p{i}" aria-labelledby="{k}-{i}"{"" if not i else " hidden"}>{self.render(b)}</div>' for i, b in enumerate(bodies)) + "</div>"
        raise SystemExit(f"{self.name}: unknown block {kind}")

ALL = [p for _, v in NAV for p in v]; LINKS = []
def text_of(h): return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"<button.*?</button>", "", h)))).strip()
def main():
    a = argparse.ArgumentParser(); a.add_argument("--base", default=SITE, help="address the site will have, for llms.txt and link previews"); base = a.parse_args().base.rstrip("/")
    from streetloom import __version__
    os.makedirs(OUT, exist_ok=True)
    for f in os.scandir(OUT): shutil.rmtree(f.path) if f.is_dir() else os.remove(f.path)   # the folder itself stays, a web server may be looking at it
    os.makedirs(os.path.join(OUT, "docs")); shutil.copytree(os.path.join(HERE, "assets"), os.path.join(OUT, "assets")); T = lambda n: open(os.path.join(HERE, "theme", n), encoding="utf8").read()
    css = T("site.css"); css += "\n" + "\n".join(l for l in HtmlFormatter(style="friendly").get_style_defs(".code").splitlines() if ".code ." in l and "linenos" not in l) + "\n" + "\n".join("[data-theme=dark] " + l for l in HtmlFormatter(style="one-dark").get_style_defs(".code").splitlines() if l.startswith(".code ."))
    for n, t in (("site.css", css), ("site.js", T("site.js"))): open(os.path.join(OUT, "assets", n), "w", encoding="utf8", newline="\n").write(t)
    pages = {n: Page(n) for n in ALL}
    for where, p, h in LINKS:
        if h and f'id="{h}"' not in pages[p].html: raise SystemExit(f"{where}: {p} has no place #{h}")
    index = []; tpl = T("page.html")
    for k, n in enumerate(ALL):
        p = pages[n]; side = "".join(f'<h2>{esc(g)}</h2><ul>' + "".join(f'<li><a href="{q}.html"{" aria-current=page" if q == n else ""}>{esc(pages[q].head["title"])}</a></li>' for q in v) + "</ul>" for g, v in NAV); toc = "".join(f'<li class="d{d}"><a href="#{i}">{t}</a></li>' for d, i, t in p.toc)
        near = "".join(f'<a class="{c}" href="{ALL[j]}.html"><small>{w}</small>{esc(pages[ALL[j]].head["title"])}</a>' for j, c, w in ((k - 1, "prev", "Previous"), (k + 1, "next", "Next")) if 0 <= j < len(ALL)); group = next(g for g, v in NAV if n in v)
        h = tpl
        for a, b in dict(TITLE=esc(p.head["title"]), DESCRIPTION=esc(p.head["description"]), GROUP=esc(group), SIDE=side, TOC=toc, BODY=p.html, NEAR=near, VERSION=__version__, REPO=REPO, NAME=n).items(): h = h.replace("{{" + a + "}}", b)
        open(os.path.join(OUT, "docs", n + ".html"), "w", encoding="utf8", newline="\n").write(h); md = f"# {p.head['title']}\n\n> {p.head['description']}\n\n" + re.sub(r"(?m)^::: auto (\w+)$", lambda m: text_of(AUTO[m[1]]()) if m[1] not in ("config", "protocol") else html.unescape(re.sub(r"<[^>]+>", "", AUTO[m[1]]()[AUTO[m[1]]().index("<pre"):])), p.raw); p.md = md; open(os.path.join(OUT, "docs", n + ".md"), "w", encoding="utf8", newline="\n").write(md)
        cut = re.split(r'(?=<h[23] id=")|(?=<section class="entry" id=")', p.html)
        for c in cut:
            m = re.match(r'<(?:h[23]|section class="entry") id="([^"]+)">(.*?)</h[23]>', c, re.S); index.append([n + ".html" + ("#" + m[1] if m else ""), p.head["title"], text_of(m[2]) if m else "", text_of(c[m.end():] if m else c)[:600]])
    open(os.path.join(OUT, "assets", "search.js"), "w", encoding="utf8", newline="\n").write("window.SEARCH=" + json.dumps(index, ensure_ascii=False, separators=(",", ":")) + ";")
    land = T("landing.html"); land = re.sub(r"\{\{code (\w+)\}\}\n(.*?)\n\{\{/code\}\}", lambda m: code(m[1], m[2]), land, flags=re.S).replace("{{VERSION}}", __version__).replace("{{REPO}}", REPO).replace("{{BASE}}", base); open(os.path.join(OUT, ".nojekyll"), "w").close(); shutil.copy(os.path.join(OUT, "docs", ALL[0] + ".html"), os.path.join(OUT, "docs", "index.html")); open(os.path.join(OUT, "index.html"), "w", encoding="utf8", newline="\n").write(land)
    for t in re.findall(r'(?:href|src|poster)="((?:docs|assets)/[^"#]+)', land):
        if not os.path.exists(os.path.join(OUT, t)): raise SystemExit(f"landing page: {t} does not exist")
    for n, p in pages.items():
        for t in re.findall(r'src="\.\./(assets/[^"]+)"', p.html):
            if not os.path.exists(os.path.join(OUT, t)): raise SystemExit(f"{n}: {t} does not exist")
    open(os.path.join(OUT, "llms.txt"), "w", encoding="utf8", newline="\n").write("# Streetloom\n\n> Driving simulator for programs: reinforcement learning, planning, perception, synthetic data and AI agents. Rust and Vulkan inside, Python, MCP and a command line outside.\n\n" + "\n".join(f"## {g}\n\n" + "\n".join(f"- [{pages[n].head['title']}]({base}/docs/{n}.md): {pages[n].head['description']}" for n in v) + "\n" for g, v in NAV)); open(os.path.join(OUT, "llms-full.txt"), "w", encoding="utf8", newline="\n").write("\n\n---\n\n".join(p.md for p in pages.values()))
    print(f"{len(pages)} pages, {len(index)} places to find, {sum(os.path.getsize(os.path.join(d, f)) for d, _, v in os.walk(OUT) for f in v) / 1e6:.1f} MB in {OUT}")
if __name__ == "__main__": main()
