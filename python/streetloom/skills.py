"""Guides for AI assistants that work with the simulator, in the SKILL.md format that coding agents load by themselves.

    streetloom skills                              # what there is
    streetloom skills install .claude/skills       # copies them to where your agent looks for skills
"""
import os, re, shutil

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "skill_files")
def names(): return sorted(n for n in os.listdir(FOLDER) if os.path.isfile(os.path.join(FOLDER, n, "SKILL.md")))
def read(name):
    """The text of a guide."""
    if name not in names(): from .plugins import unknown; raise ValueError(unknown("skill", name, names()))
    with open(os.path.join(FOLDER, name, "SKILL.md"), encoding="utf8") as f: return f.read()
def about(name): return re.search(r"(?m)^description: (.*)$", read(name))[1]
def install(folder, replace=False):
    """Copies all guides into a folder of skills and returns their paths. Those that are there already stay unless `replace`."""
    out = []
    for n in names():
        to = os.path.join(folder, n)
        if os.path.exists(to) and not replace: continue
        os.makedirs(to, exist_ok=True); out.append(shutil.copyfile(os.path.join(FOLDER, n, "SKILL.md"), os.path.join(to, "SKILL.md")))
    return out
