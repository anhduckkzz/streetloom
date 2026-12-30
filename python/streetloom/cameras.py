"""What a camera can be told, and the geometry of its picture."""
import numpy as np

LENSES = ("pinhole", "equidistant", "kannala_brandt", "ftheta", "radial", "stereographic", "equisolid")
CURVES = ("film", "clipped", "neutral", "log", "raw")
TONES = {  # curve, contrast, saturation
    "film": ("film", 1., 1.), "standard": ("neutral", 1., 1.), "vivid": ("neutral", 1.15, 1.3), "flat": ("neutral", .8, .85), "clipped": ("clipped", 1., 1.), "log": ("log", 1., 1.), "raw": ("raw", 1., 1.)}
PLAIN = dict(x=0., y=0., z=1.75, yaw=0., pitch=0., roll=0., fov=None, width=None, height=None, lens="pinhole", focal=None, center=None, k=(), exposure="fixed", ev=0., noise=False, tone="film", contrast=None, saturation=None, vignette=0., white=(1., 1., 1.), event_threshold=.3, event_spread=0., shutter=0., flare=0., drops=0., soft=0., fringe=0., bayer=False, sharpen=0., jpeg=0, glare=1., readout=0., look=None, label=None)
# Whole cameras by kind: what the lens, the sensor and the camera's own processor do. Set by eye after typical data sheets and pictures, not measured on one device. Anything given with `look` wins over it.
LOOKS = {
    "machine": dict(exposure="auto", tone="flat", contrast=.95, saturation=.85, noise=(.009, .002), bayer=True, soft=.7, sharpen=.35, jpeg=90, glare=1.5, flare=.6),                           # industrial camera behind the windscreen
    "hdr": dict(exposure="auto", tone="flat", contrast=.85, saturation=.9, noise=(.006, .0012), soft=.8, fringe=1., sharpen=.5, jpeg=92, glare=.6, white=(.97, 1., 1.04)),                      # front camera of a driver assistant, several exposures in one
    "ccd": dict(exposure="auto", tone="clipped", contrast=1.05, noise=(.010, .0025), bayer=True, soft=.62, sharpen=.3, glare=.6),                                                              # older machine camera with little range
    "log": dict(exposure="auto", tone="flat", contrast=.78, saturation=.62, noise=(.007, .0015), soft=.6, sharpen=.2, glare=.6, white=(.95, 1.01, .99)),                                      # sixteen bits squeezed into eight
    "phone": dict(exposure="auto", tone="film", contrast=1.04, saturation=.95, noise=(.008, .002), soft=.75, sharpen=.2, jpeg=70, white=(.95, 1., 1.06), shutter=.008, readout=.012),
    "action": dict(exposure="auto", tone="film", contrast=1.12, saturation=1.2, noise=(.009, .002), soft=.5, fringe=1.5, sharpen=.6, vignette=.12, jpeg=80, shutter=.008, readout=.010, flare=.8, drops=.5),
    "dashcam": dict(exposure="auto", tone="standard", contrast=.95, saturation=1.1, noise=(.010, .0025), bayer=True, soft=.85, fringe=2., sharpen=.9, vignette=.2, jpeg=55, shutter=.012, readout=.018, glare=1.6, flare=1., drops=.6),
    "cinema": dict(exposure="auto", tone="film", noise=(.004, .001), soft=.45, vignette=.15, shutter=.02, flare=1., glare=1.2)}

def _pair(v): return (float(v), float(v)) if np.ndim(v) == 0 else (float(v[0]), float(v[1]))
def _radial(k, t): t2 = t * t; return t * (1 + t2 * (k[0] + t2 * (k[1] + t2 * k[2])))
def settle(cam, width, height):
    """All settings of a camera, with the defaults and what follows from others filled in."""
    bad = [n for n in cam if n not in PLAIN]
    if bad: raise ValueError(f"unknown camera setting {bad[0]!r}; choose from {tuple(PLAIN)}")
    look = cam.get("look")
    if look is not None and look not in LOOKS: raise ValueError(f"unknown look {look!r}; choose from {tuple(LOOKS)}")
    c = {**PLAIN, **LOOKS.get(look, {}), **cam}; w, h = c["width"], c["height"] = int(c["width"] or width), int(c["height"] or height)
    if c["lens"] not in LENSES: raise ValueError(f"unknown lens {c['lens']!r}; choose from {LENSES}")
    if c["tone"] not in TONES: raise ValueError(f"unknown tone {c['tone']!r}; choose from {tuple(TONES)}")
    if c["exposure"] not in ("fixed", "auto"): raise ValueError("exposure is 'fixed' or 'auto'")
    if len(c["k"]) > 6: raise ValueError("a lens has at most 6 coefficients")
    c["k"] = [float(v) for v in c["k"]] + [0.] * (6 - len(c["k"])); kind = LENSES.index(c["lens"]); f = _pair(c["focal"]) if c["focal"] is not None else (0., 0.); mid = _pair(c["center"]) if c["center"] is not None else (w / 2, h / 2)
    if kind == 0:
        if any(c["k"]): raise ValueError("a pinhole has no coefficients; use lens='radial'")
        if f[0] and f[0] == f[1] and mid == (w / 2, h / 2): c["fov"] = float(np.degrees(2 * np.arctan(w / 2 / f[0])))   # an ordinary camera after all
        elif f[0] or mid != (w / 2, h / 2): kind = 4
    if c["fov"] is None: c["fov"] = 70. if kind in (0, 4) else 190.
    if not 0 < c["fov"] < (180 if kind in (0, 4) else 220.1): raise ValueError(f"a field of view of {c['fov']} degrees does not fit this lens")
    if kind == 4:  # here `fov` tells how far the picture reaches to the sides; the corners see more
        if not f[0]: f = (w / 2 / _radial(c["k"], np.tan(np.radians(c["fov"] / 2))),) * 2
        r = max(np.hypot((x - mid[0]) / f[0], (y - mid[1]) / f[1]) for x in (0, w) for y in (0, h)); a = np.linspace(0, np.radians(85), 20000); q = _radial(c["k"], np.tan(a)); n = int(np.argmax(np.diff(q) <= 0)) if (np.diff(q) <= 0).any() else len(q) - 1
        if q[n] < r: raise ValueError("these coefficients cannot fill the corners of the picture")
        c["cut"] = float(np.degrees(2 * a[np.searchsorted(q[:n + 1], r)])) * 1.002
    else: c["cut"] = c["fov"]
    if kind not in (0, 3, 4) and not f[0]: f = (w / 2 / float(_out(kind, c["k"], np.radians(c["fov"] / 2))),) * 2
    if kind == 0: f = (w / 2 / np.tan(np.radians(c["fov"]) / 2),) * 2
    if kind == 3: f = (1., 1.)
    c["kind"], c["focal"], c["center"] = kind, f, mid; n = c["noise"]; c["noise"] = (.012, .002) if n is True else (0., 0.) if not n else _pair(n); curve, a, b = TONES[c["tone"]]; c["curve"] = curve; c["contrast"] = a if c["contrast"] is None else float(c["contrast"]); c["saturation"] = b if c["saturation"] is None else float(c["saturation"]); c["event_threshold"] = _pair(c["event_threshold"])
    if min(c["event_threshold"]) <= 0: raise ValueError("event thresholds must be above 0")
    if c["jpeg"] and not 1 <= c["jpeg"] <= 100: raise ValueError("jpeg is a quality from 1 to 100, or 0 for none")
    c["bayer"], c["jpeg"] = bool(c["bayer"]), float(c["jpeg"])
    if max(float(c["soft"]), float(c["fringe"])) > 8: raise ValueError("soft and fringe go up to 8 pixels")
    for n in ("shutter", "flare", "drops", "soft", "fringe", "sharpen", "glare", "readout"):
        c[n] = float(c[n])
        if not 0 <= c[n] < 100: raise ValueError(f"{n} must be 0 or more")
    return c
def row(c):
    """The numbers `ls_create` wants."""
    return [c["x"], c["y"], c["z"], c["yaw"], c["pitch"], c["roll"], c["cut"], c["width"], c["height"], c["kind"], *(c["focal"] if c["kind"] else (0, 0)), *(c["center"] if c["kind"] else (0, 0)), *c["k"], c["exposure"] == "auto", c["ev"], *c["noise"], CURVES.index(c["curve"]), c["contrast"], c["saturation"], c["vignette"], *c["white"], *c["event_threshold"], c["event_spread"], c["shutter"], c["flare"], c["drops"], c["soft"], c["fringe"], c["sharpen"], c["jpeg"], c["glare"], c["bayer"], c["readout"]]

def _out(kind, k, a):
    """Distance from the centre, in focal lengths, of a ray at angle `a` to the axis."""
    a = np.asarray(a, float)
    if kind in (0, 4): return _radial(k, np.tan(np.minimum(a, 1.57)))
    if kind == 3: r = np.linspace(0, 20000, 200001); q = np.polyval(k[::-1], r); n = int(np.argmax(np.diff(q) <= 0)) + 1 if (np.diff(q) <= 0).any() else len(q); return np.interp(a, q[:n], r[:n])
    a2 = a * a; return a if kind == 1 else a * (1 + a2 * (k[0] + a2 * (k[1] + a2 * (k[2] + a2 * k[3])))) if kind == 2 else 2 * np.tan(a / 2) if kind == 5 else 2 * np.sin(a / 2)
def axes(c):
    """Rows: right, down and forward of the camera in the car's frame (forward, left, up)."""
    (sy, cy), (sp, cp), (sr, cr) = ((np.sin(np.radians(c[n])), np.cos(np.radians(c[n]))) for n in ("yaw", "pitch", "roll")); r, u = np.array([sy, -cy, 0]), np.array([-cy * sp, -sy * sp, cp]); return np.stack([r * cr - u * sr, -(u * cr + r * sr), [cy * cp, sy * cp, sp]])
def project(c, points):
    """Where points of the car's frame (forward, left, up, metres) land in the picture of camera `c` (one of `env.camera_list`): x and y in pixels, and whether the lens sees them."""
    p = (np.asarray(points, float) - [c["x"], c["y"], c["z"]]) @ axes(c).T; s = np.hypot(p[..., 0], p[..., 1]); a = np.arctan2(s, p[..., 2]); r = _out(c["kind"], c["k"], a) / np.maximum(s, 1e-12); xy = p[..., :2] * r[..., None] * c["focal"] + c["center"]
    return xy, (a <= np.radians(c["cut"]) / 2 if c["kind"] else p[..., 2] > 0) & (xy >= 0).all(-1) & (xy < [c["width"], c["height"]]).all(-1)
def corners(box):
    """The 8 corners of boxes from `obs["boxes"]`, in the car's frame. Slopes are left out: boxes stand upright on the plane of the car."""
    b = np.asarray(box, float); s, k = np.sin(b[..., 17, None]), np.cos(b[..., 17, None]); f = np.array([[(i >> a & 1) - .5 for a in range(3)] for i in range(8)]); x, y, z = (b[..., 14 + a, None] * f[:, a] for a in range(3)); return np.stack([b[..., 11, None] + x * k - y * s, b[..., 12, None] + x * s + y * k, b[..., 13, None] + z], -1)
def event_list(count, times, dt=.05):
    """Single events of one picture in order of time: seconds since the last step, x, y and polarity (1 brighter, 0 darker). `count` and `times`: one camera of `obs["events"]` and `obs["event_times"]`."""
    count, times = (np.asarray(a.cpu() if hasattr(a, "cpu") else a) for a in (count, times)); y, x = np.nonzero(count); n = count[y, x].astype(int); m = np.abs(n); at = (times[y, x].astype(float) - 1) / 254 * dt; i = np.repeat(np.arange(len(n)), m); k = np.arange(len(i)) - np.repeat(np.cumsum(m) - m, m)
    t = at[i, 0] + (at[i, 1] - at[i, 0]) * k / np.maximum(m[i] - 1, 1); o = np.argsort(t, kind="stable"); return t[o], x[i][o], y[i][o], (n[i][o] > 0).astype(np.uint8)
