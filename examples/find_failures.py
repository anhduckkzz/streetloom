"""Finds situations in which a simple driver hits somebody, and films the worst one together with four ways it could have gone.

    python examples/find_failures.py [folder]
"""
import os, sys
import numpy as np
import streetloom
from streetloom.dataset import _Video
from streetloom.search import search

def driver(obs):
    """Follows the route at 30 km/h and brakes for whoever is straight ahead. It does not see people who are about to step into the road."""
    route, ego, others = obs["route"], obs["ego"], obs["objects"]; ahead = np.where((others[..., 0] > 0) & (np.abs(others[..., 2]) < 1.5) & (others[..., 1] > 0), others[..., 1] - 4.6, 99).min(1)
    ahead = np.where(ego[:, 9] >= 2, np.minimum(ahead, ego[:, 10]), ahead); speed = np.minimum(np.minimum(ego[:, 8], 8.5), np.sqrt(np.maximum(6 * (ahead - 2), 0)))
    return np.stack([np.clip((speed - ego[:, 3]) * .6, -1, .6), np.clip(1.6 * np.arctan2(route[:, 2, 1], route[:, 2, 0]), -1, 1)], 1)

if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "failures"; os.makedirs(folder, exist_ok=True)
    report = search(driver, "surprises", tries=600, seed=1, say=print); print(report); report.save(os.path.join(folder, "report.json"))
    worst = next((f for f in report.failures if f.avoidable), None)
    if worst is None: sys.exit("no crash that could have been avoided: a good driver, or too few tries")
    above = [dict(x=-6.5, z=3.2, pitch=-12, fov=75)]; before = worst.avoidable + .25      # seen from above and behind, a little before it was too late
    env = report.before(worst, driver, before, cameras=above, width=640, height=360, outputs=("rgb",))
    ways = env.what_if({"as it went": driver, "braking": (-1, 0), "swerving left": [(0, .12)] * 14 + [(0, -.12)] * 14 + [(-.5, 0)], "built-in driver": None}, seconds=before + 1.5, images=True); print(*ways, sep="\n")
    film = _Video(os.path.join(folder, "four_ways.mp4"), 1280, 720, 10); longest = max(len(w.pictures) for w in ways)
    for i in range(longest + 10):      # a way that has ended stands still
        p = [w.pictures[min(i, len(w.pictures) - 1)] for w in ways]; film.add(np.ascontiguousarray(np.concatenate([np.concatenate(p[:2], 1), np.concatenate(p[2:], 1)])))
    film.close(); env.close()
