"""Puts the engine and the maps into the wheel. Build the engine first: cargo build --release, then: python -m build --wheel (or pip wheel . --no-deps)."""
import os, shutil
from setuptools import setup
from setuptools.command.build_py import build_py

ROOT = os.path.dirname(os.path.abspath(__file__)); NAME = "streetloom.dll" if os.name == "nt" else "libstreetloom.so"
ENGINE = next((p for p in (os.environ.get("STREETLOOM_LIB", ""), os.path.join(ROOT, "target", "release", NAME), os.path.join(ROOT, "bin", NAME)) if p and os.path.isfile(p)), None)

class Build(build_py):
    def run(self):
        super().run()
        if self.editable_mode: return      # an editable install finds both in the source folder
        to = os.path.join(self.build_lib, "streetloom"); os.makedirs(os.path.join(to, "maps"), exist_ok=True)
        for m in ("hills.xodr", "region.xodr"): shutil.copy(os.path.join(ROOT, "maps", m), os.path.join(to, "maps", m))
        if ENGINE: shutil.copy(ENGINE, os.path.join(to, NAME))
        else: print("warning: the engine is not built, the package will need STREETLOOM_LIB")

try:
    from setuptools.command.bdist_wheel import bdist_wheel
except ImportError:
    from wheel.bdist_wheel import bdist_wheel
class Wheel(bdist_wheel):
    """One wheel for each system, for every version of Python 3."""
    def get_tag(self):
        import sysconfig
        return "py3", "none", (os.environ.get("STREETLOOM_PLATFORM") or sysconfig.get_platform()).replace("-", "_").replace(".", "_") if ENGINE else "any"

setup(cmdclass={"build_py": Build, "bdist_wheel": Wheel})
