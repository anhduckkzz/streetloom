"""Helpers for obs["voxel"], what fills the space round the car (make(voxels=True)).

    env = streetloom.make(voxels=True)                                     # 200 x 200 x 16 cubes of 40 cm, the grid of Occ3D-nuScenes
    obs = env.reset()
    obs["voxel"][0, i, j, k]                                               # class of the cube from env.voxels["x"][0] + i * size on, and so on; 0 = nothing there
    voxel.occ3d(obs["voxel"])                                              # the same with the labels of Occ3D-nuScenes, 17 = free
    voxel.seen(env, obs)                                                   # which cubes the cameras see; the others nobody can know from the pictures
"""
import numpy as np
from .cameras import axes, project

OCC3D = ("others", "barrier", "bicycle", "bus", "car", "construction_vehicle", "motorcycle", "pedestrian", "traffic_cone", "trailer", "truck", "driveable_surface", "other_flat", "sidewalk", "terrain", "manmade", "vegetation", "free")
_TO = np.zeros(32, np.uint8)
for a, b in {0: 17, 1: 11, 2: 13, 3: 15, 4: 15, 5: 1, 6: 15, 7: 15, 8: 15, 9: 16, 10: 14, 11: 17, 12: 7, 13: 7, 18: 6, 19: 2, 14: 4, 15: 10, 16: 3, 20: 0, 21: 0, 22: 0, 24: 11}.items(): _TO[a] = b

def occ3d(voxel):
    """Labels of Occ3D-nuScenes (see OCC3D) instead of those of the simulator. Array or tensor in, the same out."""
    if hasattr(voxel, "cpu"): import torch; return torch.from_numpy(_TO).to(voxel.device)[voxel.long()]
    return _TO[voxel]
def centers(env):
    """Middle of every cube in the car's frame: (x, y, z, 3)."""
    v = env.voxels; return np.stack(np.meshgrid(*(v[a][0] + (np.arange(n) + .5) * v["size"] for a, n in zip("xyz", v["shape"])), indexing="ij"), -1)
def seen(env, obs, world=0):
    """(x, y, z) bool: cubes of one world that at least one camera sees, filled or empty: their middle is in its picture and not behind what it sees there. Needs the "depth" output; takes about a second on the CPU."""
    p = centers(env).reshape(-1, 3); out = np.zeros(len(p), bool)
    for i, c in enumerate(env.camera_list):
        d = obs["depth"][i][world] if isinstance(obs["depth"], list) else obs["depth"][world, i]; d = np.asarray(d.cpu() if hasattr(d, "cpu") else d); xy, ok = project(c, p); k = np.flatnonzero(ok & ~out); q = p[k] - [c["x"], c["y"], c["z"]]
        far = np.linalg.norm(q, axis=1) if c["kind"] else q @ axes(c)[2]; x, y = xy[k].astype(int).T; there = d[y.clip(0, d.shape[0] - 1), x.clip(0, d.shape[1] - 1)]; out[k] = (there == 0) | (far <= there + .87 * env.voxels["size"])
    return out.reshape(env.voxels["shape"])
