"""Cases that are hard for a network, one at a time.

    streetloom.hard.generate("out", "worn_lines", frames=200, formats=("culane", "coco"))      # drives until it has so many
    streetloom.hard.cases(row)                                                                     # which of them a frame of a data set shows; also in frames.jsonl as "cases"

Each case is what the simulator is set to and what must be in the picture. CASES["mine"] = Case(...) adds one."""
from dataclasses import dataclass, field
from typing import Callable

VEHICLES = ("car", "truck", "bus"); PEOPLE = ("person", "rider")
@dataclass
class Case:
    about: str
    shows: Callable = lambda row: True                     # whether a frame (a row of frames.jsonl) is one
    make: dict = field(default_factory=dict)              # settings for streetloom.make
def _any(good, many=1): return lambda row: any(sum(bool(good(t, c)) for t in c["objects"]) >= many for c in row["cameras"])
def _edge(t, c): b = t["full"]; return b[0] <= 0 or b[2] >= c["width"]

CASES = {
    "hidden_person": Case("A person or rider within 50 m of whom less than 40 % can be seen", _any(lambda t, c: t["cls"] in PEOPLE and t["visibility"] < .4 and t["distance"] < 50), dict(pedestrians=120)),
    "hidden_vehicle": Case("A vehicle within 60 m of which less than 40 % can be seen", _any(lambda t, c: t["cls"] in VEHICLES and t["visibility"] < .4 and t["distance"] < 60), dict(vehicles=100)),
    "cut_vehicle": Case("A vehicle within 15 m that the edge of the picture cuts", _any(lambda t, c: t["cls"] in VEHICLES and t["distance"] < 15 and _edge(t, c)), dict(vehicles=100)),
    "far_person": Case("A person farther than 50 m", _any(lambda t, c: t["cls"] == "person" and t["distance"] > 50), dict(pedestrians=120)),
    "far_light": Case("A traffic light seen from the front, farther than 60 m", _any(lambda t, c: t["cls"] == "traffic light" and t.get("color") and t["distance"] > 60)),
    "crowd": Case("Eight people or more in one picture", _any(lambda t, c: t["cls"] == "person", 8), dict(pedestrians=500)),
    "child": Case("A child within 40 m", _any(lambda t, c: t.get("age") == "child" and t["distance"] < 40), dict(pedestrians=120)),
    "lying": Case("Somebody who has fallen within 50 m", _any(lambda t, c: t.get("lying") and t["cls"] in ("person", "bicycle", "motorcycle") and t["distance"] < 50), dict(scenario=("person_falls", "cyclist_falls"))),
    "worn_lines": Case("Road paint of which half or more is gone", lambda row: row.get("worn_paint", 0) >= .5, dict(worn_paint=(.5, .9))),
    "night": Case("At night, with somebody within 40 m", lambda row: row["weather"] in ("night", "night_rain") and _any(lambda t, c: t["cls"] in PEOPLE and t["distance"] < 40)(row), dict(weather="night", pedestrians=120)),
    "wet": Case("A wet road", lambda row: row["weather"] in ("rain", "night_rain", "after_rain", "storm"), dict(weather="rain")),
    "fog": Case("Mist, with a vehicle between 20 and 80 m", lambda row: row["weather"] == "mist" and _any(lambda t, c: t["cls"] in VEHICLES and 20 < t["distance"] < 80)(row), dict(weather="mist")),
    "low_sun": Case("The sun is low", lambda row: row["weather"] in ("sunset", "morning"), dict(weather="sunset")),
}
def cases(row):
    """Names of all cases that a frame shows."""
    return [n for n, c in CASES.items() if c.shows(row)]
def generate(folder, case, frames=100, formats=("coco",), apart=1., limit=None, seed=0, dataset=None, **make):
    """A data set with nothing but this case. `apart`: seconds between two frames of a drive, so that they differ. `limit`: gives up after so many frames looked at, 50 for each one wanted unless given. `dataset`: more for streetloom.Dataset, the rest for streetloom.make. Gives how many it found."""
    from . import make as env_, scenario
    from .dataset import Dataset, OUTPUTS
    if case not in CASES: raise ValueError(f"unknown case {case!r}; choose from {tuple(CASES)}")
    c = CASES[case]; k = {**dict(cameras="front", device="cpu", outputs=OUTPUTS, max_steps=400), **c.make, **make}
    if isinstance(k.get("scenario"), (tuple, list)): k["scenario"] = scenario.pick(*(getattr(scenario, s) if isinstance(s, str) else s for s in k["scenario"]))
    with env_(**k) as env, Dataset(folder, env, formats, every=max(1, round(apart / env.dt)), keep=c.shows, **(dataset or {})) as d:
        env.reset(seed=seed); looked = 0; limit = limit or 50 * frames
        while d.written < frames and looked < limit: d.step(); looked += env.worlds if d._n % d.every == 0 else 0
        return d.written
