"""The documentation: it builds, and its Python examples run. Blocks marked `notest` need a GPU with PyTorch, a second machine or files that are not here."""
import os, re, runpy, subprocess, sys, tempfile
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); PAGES = os.path.join(ROOT, "docs", "pages")
def blocks(name): return re.findall(r"(?m)^```python(?! notest)[^\n]*\n(.*?)^```", open(os.path.join(PAGES, name), encoding="utf8").read(), re.S)

@pytest.mark.parametrize("name", [n for n in sorted(os.listdir(PAGES)) if blocks(n)])
def test_examples(name, tmp_path, monkeypatch):
    from streetloom import plugins
    monkeypatch.chdir(tmp_path); monkeypatch.setattr(plugins, "_own", {k: dict(v) for k, v in plugins._own.items()}); space = {"__name__": "docs"}   # the blocks of a page follow on each other
    for i, b in enumerate(blocks(name)): exec(compile(b, f"{name}, block {i + 1}", "exec"), space)
    for v in list(space.values()):
        if hasattr(v, "close") and type(v).__name__ == "Env": v.close()

def test_builds(tmp_path):
    pytest.importorskip("markdown"); pytest.importorskip("pygments")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "docs", "build.py")], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.path.join(ROOT, "python"), "PYTHONIOENCODING": "utf8"})
    assert r.returncode == 0, r.stderr; site = os.path.join(ROOT, "docs", "site")
    for f in ("index.html", "llms.txt", "llms-full.txt", "docs/api.html", "docs/mcp.md"): assert os.path.getsize(os.path.join(site, f)) > 1000
    everything = open(os.path.join(site, "llms-full.txt"), encoding="utf8").read(); assert "::: auto" not in everything
