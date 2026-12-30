"""Files too large for the package: the city, and weights of networks. They are downloaded once, checked, and kept in a folder of your user account.

    streetloom download city          # 1.55 GB, needed for everything that renders or drives
    streetloom download natural       # 25 MB, a network for make(neural="natural")

The folder is `home()`: STREETLOOM_HOME if set, else %LOCALAPPDATA%\\streetloom on Windows and ~/.cache/streetloom elsewhere.
"""
import hashlib, os, sys, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
RELEASE = "https://github.com/anhduckkzz/streetloom/releases/download/v2.0.0/"
CITY = (("city.lsp", 380000000, "085c26a65dcebf1c84c254f138e66d85bcd919ac9a8070747e7352f1ef645f8d"), ("city.lsp.1", 380000000, "160f47144011869ee1ea46a3a962ed78ef96e97e9e7746786e3bad2e49d3baad"),
        ("city.lsp.2", 380000000, "de85ddd6fe9c4b627204f104cc8f65cb9e071dd91cbbbf952e52038eb5b9c239"), ("city.lsp.3", 194213488, "ea7a9ce71ba05070934667ddce4b5801801a62e2c195bb5dd871b1e355bf74c3"),
        ("detail.lsp", 214312688, "0eed03feac8e7b7fb6f8074897234d55d57eb05f7e366f61b53a749568392049"))

def home():
    h = os.environ.get("STREETLOOM_HOME") or (os.path.join(os.environ["LOCALAPPDATA"], "streetloom") if os.name == "nt" and os.environ.get("LOCALAPPDATA") else os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "streetloom")); return os.path.abspath(h)
def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
def fetch(url, path, size, sha256, headers={}, quiet=False):
    """Downloads to `path` unless it is there already, goes on where an earlier try broke off, and checks the result."""
    if os.path.isfile(path) and os.path.getsize(path) == size: return path
    os.makedirs(os.path.dirname(path), exist_ok=True); part = path + ".part"; have = os.path.getsize(part) if os.path.isfile(part) else 0; name = os.path.basename(path)
    if have > size: os.remove(part); have = 0
    if have < size:
        ask = urllib.request.Request(url, headers={"User-Agent": "streetloom", **headers, **({"Range": f"bytes={have}-"} if have else {})})
        try: r = urllib.request.urlopen(ask, timeout=60)
        except urllib.error.URLError as e: raise ConnectionError(f"could not download {name} from {url}: {getattr(e, 'reason', e)}") from e
        with r:
            if have and r.status != 206: have = 0
            with open(part, "ab" if have else "wb") as f:
                last = -1
                while True:
                    b = r.read(1 << 20)
                    if not b: break
                    f.write(b); have += len(b); now = have * 20 // size
                    if not quiet and now != last: last = now; print(f"\r{name}: {have / 1e6:.0f} of {size / 1e6:.0f} MB", end="", file=sys.stderr, flush=True)
        if not quiet: print(file=sys.stderr)
    if os.path.getsize(part) < size: raise ConnectionError(f"the download of {name} broke off; run it again to go on")
    if os.path.getsize(part) != size or _sha(part) != sha256: os.remove(part); raise OSError(f"{name} arrived damaged and was deleted; try again")
    os.replace(part, path); return path

def pack():
    """The city data: STREETLOOM_PACK, or in `assets` of a source checkout, or downloaded. None if there is none."""
    given = os.environ.get("STREETLOOM_PACK")
    if given: return given
    for p in (os.path.join(ROOT, "assets", "city_hd.lsp"), os.path.join(ROOT, "assets", "city.lsp"), os.path.join(home(), "city.lsp")):
        if os.path.isfile(p) and (not p.startswith(home()) or all(os.path.isfile(os.path.join(home(), n)) for n, *_ in CITY)): return p
    return None
def download_city(quiet=False):
    for n, size, sha in CITY: fetch(RELEASE + n, os.path.join(home(), n), size, sha, quiet=quiet)
    return os.path.join(home(), CITY[0][0])

def maps():
    """Maps that come along, by name."""
    out = {}
    for d in (os.path.join(ROOT, "maps"), os.path.join(HERE, "maps")):
        if os.path.isdir(d): out.update({os.path.splitext(f)[0]: os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".xodr")})
    return out
def find_map(v):
    """A path as it is, or the path behind a name."""
    if v is None or v in ("city", ""): return None
    v = os.fspath(v)
    if os.path.isfile(v): return v
    if os.path.splitext(v)[1] or os.sep in v or "/" in v: raise FileNotFoundError(f"there is no map {v}")
    from .plugins import get; return get("map", v)
def library():
    name = "streetloom.dll" if os.name == "nt" else "libstreetloom.so"
    for p in (os.environ.get("STREETLOOM_LIB", ""), os.path.join(HERE, name), os.path.join(ROOT, "bin", name), os.path.join(ROOT, name), os.path.join(ROOT, "target", "release", name)):
        if p and os.path.isfile(p): return p
    raise FileNotFoundError(f"{name} not found; install a wheel for this system, build it with cargo build --release, or set STREETLOOM_LIB")
