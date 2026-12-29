"""Pictures that steer an image or video generator: outlines and the lane map, next to the colours, depth and classes every camera has anyway.

    obs = env.reset()
    outline = streetloom.edges(obs["rgb"])                      # 255 on outlines, for all worlds and cameras at once
    lanes = env.lanes()                                         # lines in the car's frame: lanes, borders, crossings, stop lines
    picture = streetloom.draw_lanes(env.camera_list[0], lanes)  # as the camera would see them, nothing hides them
    plan = streetloom.lane_plan(lanes)                          # from above, forward is up
"""
import numpy as np
from .cameras import axes, project

KINDS = ("centre", "divider", "middle", "edge", "way", "crossing", "stop")
COLORS = {"divider": (235, 235, 235), "middle": (255, 205, 40), "edge": (60, 150, 255), "crossing": (70, 220, 120), "stop": (255, 70, 60), "centre": (110, 110, 110), "way": (190, 90, 230)}
WIDTH = {"crossing": 3., "stop": .4}   # metres; other lines .15

def edges(rgb, low=.06, high=.16, smooth=True):
    """Outlines of pictures (..., height, width, 3) of 8 bit, a tensor or an array: 255 on an outline, else 0. After Canny (1986): a line is as thin as one pixel; it starts where the brightness changes by `high`
    (a share of the whole range, per pixel) and goes on while it changes by `low`. `smooth`: blur a little first, so that noise and texture draw fewer lines."""
    if not 0 < low <= high: raise ValueError("0 < low <= high")
    if rgb.shape[-1] != 3: raise ValueError("edges wants pictures with 3 colours")
    tensor = not isinstance(rgb, np.ndarray)
    if tensor: import torch; where, zeros, cat, big = torch.where, torch.zeros_like, torch.cat, torch.maximum; v = rgb.float()
    else: where, zeros, cat, big = np.where, np.zeros_like, np.concatenate, np.maximum; v = rgb.astype(np.float32)
    v = (v[..., 0] * .299 + v[..., 1] * .587 + v[..., 2] * .114) / 255.
    def move(a, dy, dx, edge=True):
        """`a` moved so that each pixel holds its neighbour at (dy, dx). Beyond the border: the border again, or nothing."""
        if dy: b = a[..., dy:, :] if dy > 0 else a[..., :dy, :]; c = (a[..., -1:, :] if dy > 0 else a[..., :1, :]); c = c if edge else c & False; a = cat([b] + [c] * dy if dy > 0 else [c] * -dy + [b], -2)
        if dx: b = a[..., dx:] if dx > 0 else a[..., :dx]; c = (a[..., -1:] if dx > 0 else a[..., :1]); c = c if edge else c & False; a = cat([b] + [c] * dx if dx > 0 else [c] * -dx + [b], -1)
        return a
    if smooth:
        for a, b in ((0, 1), (1, 0)): v = .4026 * v + .2442 * (move(v, a, b) + move(v, -a, -b)) + .0545 * (move(v, 2 * a, 2 * b) + move(v, -2 * a, -2 * b))
    l, r = move(v, 0, -1), move(v, 0, 1); gx = (2 * (r - l) + move(r, -1, 0) - move(l, -1, 0) + move(r, 1, 0) - move(l, 1, 0)) / 8; u, d = move(v, -1, 0), move(v, 1, 0); gy = (2 * (d - u) + move(d, 0, -1) - move(u, 0, -1) + move(d, 0, 1) - move(u, 0, 1)) / 8
    g = (gx * gx + gy * gy) ** .5 * 2; ax, ay = abs(gx), abs(gy); top = zeros(g) > 1
    for on, (dy, dx) in (((ay <= .4142 * ax), (0, 1)), ((ax < .4142 * ay), (1, 0)), ((ay > .4142 * ax) & (ax >= .4142 * ay) & (gx * gy > 0), (1, 1)), ((ay > .4142 * ax) & (ax >= .4142 * ay) & (gx * gy <= 0), (1, -1))): top = top | on & (g > move(g, dy, dx)) & (g >= move(g, -dy, -dx))
    weak = top & (g >= low); on = top & (g >= high); n = -1
    while True:   # strong lines grow along weak ones until nothing changes
        for _ in range(8): on = weak & (on | move(on, 0, 1, False) | move(on, 0, -1, False)); on = weak & (on | move(on, 1, 0, False) | move(on, -1, 0, False) | move(on, 1, 1, False) | move(on, -1, -1, False) | move(on, 1, -1, False) | move(on, -1, 1, False))
        m = int(on.sum())
        if m == n: break
        n = m
    return (on.to(rgb.dtype) if tensor else on.astype(np.uint8)) * 255

def _strips(lanes, kinds, step=.5):
    """Each line as a row of flat strips on the road: kind, 4 corners."""
    for l in lanes:
        k = l["kind"]
        if k not in kinds: continue
        p = np.asarray(l["points"], float); d = np.linalg.norm(np.diff(p, axis=0), axis=1); p = p[np.r_[True, d > 1e-6]]
        if len(p) < 2: continue
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; q = np.linspace(0, s[-1], max(int(np.ceil(s[-1] / step)), 1) + 1); p = np.stack([np.interp(q, s, p[:, a]) for a in range(3)], 1)
        t = np.gradient(p[:, :2], axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9); n = np.stack([-t[:, 1], t[:, 0], 0 * t[:, 0]], 1) * WIDTH.get(k, .15) / 2; a, b = p + n, p - n
        yield k, np.stack([a[:-1], a[1:], b[1:], b[:-1]], 1)
def _fill(image, quads, color):
    """Paints convex quadrilaterals (n, 4, 2), in pixels, each at least about a pixel wide."""
    h, w = image.shape[:2]
    for q in quads:
        x0, y0 = np.maximum(np.floor(q.min(0) - .5), 0).astype(int); x1, y1 = np.minimum(np.ceil(q.max(0) + .5), [w, h]).astype(int)
        if x0 >= x1 or y0 >= y1: continue
        e = np.roll(q, -1, 0) - q; turn = np.sign(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1))) or 1.; y, x = np.mgrid[y0:y1, x0:x1] + .5; inside = np.ones(x.shape, bool)
        for (px, py), (ex, ey) in zip(q, e):
            l = np.hypot(ex, ey)
            if l > 1e-9: inside &= turn * (ex * (y - py) - ey * (x - px)) / l > -.5
        image[y0:y1, x0:x1][inside] = color
ORDER = ("crossing", "way", "centre", "edge", "divider", "middle", "stop")
def draw_lanes(cam, lanes, kinds=("divider", "middle", "edge", "crossing", "stop"), image=None, near=.3):
    """The lane map as camera `cam` (one of `env.camera_list`) sees it, 8 bit colours on black or on a copy of `image`. Lines are painted on the road; houses and cars do not hide them. For any lens."""
    out = np.zeros((cam["height"], cam["width"], 3), np.uint8) if image is None else np.array(image, np.uint8); down = axes(cam)[2]; at = np.array([cam["x"], cam["y"], cam["z"]])
    for k in ORDER:
        for _, q in _strips(lanes, {k} & set(kinds)):
            deep = (q - at) @ down; far = np.linalg.norm(q - at, axis=-1); wide = np.arccos(np.clip(deep / np.maximum(far, 1e-9), -1, 1)) if cam["kind"] else None
            if cam["kind"]: q = q[(wide <= np.radians(cam["cut"]) / 2).all(1) & (far > near).all(1)]
            else:   # a strip that reaches behind the camera is cut in front of it, along its length
                q = q.copy(); q = q[(deep > near).any(1)]; deep = (q - at) @ down
                for a, b in ((0, 1), (1, 0), (3, 2), (2, 3)): m = (deep[:, a] <= near) & (deep[:, b] > near); t = ((near - deep[m, a]) / (deep[m, b] - deep[m, a]))[:, None]; q[m, a] += t * (q[m, b] - q[m, a])
                q = q[((q - at) @ down > near * .99).all(1)]
            if len(q): p, _ = project(cam, q); _fill(out, p[(np.abs(p) < 1e5).all((1, 2))], COLORS[k])
    return out
def lane_plan(lanes, size=512, reach=60., kinds=ORDER):
    """The lane map from above: a picture of `size` x `size` pixels, the car in the middle, forward up, `reach` metres each way."""
    out = np.zeros((size, size, 3), np.uint8); s = size / (2 * reach)
    for k in ORDER:
        for _, q in _strips(lanes, {k} & set(kinds)): _fill(out, np.stack([size / 2 - q[..., 1] * s, size / 2 - q[..., 0] * s], -1), COLORS[k])
    return out
