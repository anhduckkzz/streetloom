"""The neural output, with networks made here: real weights are not part of the project. Needs PyTorch and a GPU."""
import numpy as np, pytest
import streetloom
torch = pytest.importorskip("torch")
from streetloom.neural import Painter, _network

@pytest.fixture(scope="module")
def weights(tmp_path_factory): torch.manual_seed(0); f = tmp_path_factory.mktemp("w") / "net.pth"; torch.save(_network(16).state_dict(), f); return f
def test_a_network_that_does_nothing_changes_nothing():
    x = np.random.default_rng(0).integers(0, 256, (2, 3, 45, 61, 3), np.uint8); y = Painter(lambda v: v)(x); assert y.dtype == np.uint8 and y.shape == x.shape and (y == x).all()
def test_amount(weights):
    x = np.random.default_rng(0).integers(0, 256, (40, 64, 3), np.uint8); none, some, full = (Painter(weights, amount=a)(x).astype(int) for a in (0, .5, 1)); assert (none == x).all() and (full != x).mean() > .5 and np.abs(some - (x + full) / 2).max() <= 1.5
def test_wrong_file(tmp_path):
    torch.save({"a": torch.zeros(3)}, tmp_path / "x.pth")
    with pytest.raises(ValueError, match="does not hold"): Painter(tmp_path / "x.pth")
def test_no_code_from_files(tmp_path):
    torch.save({"enc1.0.weight": test_amount}, tmp_path / "x.pth")
    with pytest.raises(Exception, match="(?i)weights.only"): Painter(tmp_path / "x.pth")
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_in_the_simulator(weights, device):
    env = streetloom.make(worlds=2, cameras="front", width=320, height=180, device=device, neural=str(weights)); o = env.reset(seed=1); a, b = o["rgb"], o["neural"]; assert type(a) is type(b) and a.shape == b.shape and a.dtype == b.dtype
    same = Painter(weights)(a); assert (same == b).all() and not (a == b).all(); env.close()
def test_cameras_of_different_sizes(weights):
    env = streetloom.make(cameras=[dict(x=1.2), dict(x=1.2, width=200, height=100)], width=320, height=180, device="cpu", neural=dict(weights=weights, amount=.5)); o = env.reset(seed=1); assert [p.shape for p in o["neural"]] == [p.shape for p in o["rgb"]]; env.close()
def test_needs_pictures(weights):
    with pytest.raises(ValueError, match="needs cameras"): streetloom.make(neural=str(weights), outputs="depth", device="cpu")
def test_steady(weights):
    """What did not move keeps its change; a new start forgets it."""
    x = np.random.default_rng(0).integers(0, 256, (1, 1, 40, 64, 3), np.uint8); still = np.zeros((1, 1, 40, 64, 2), np.float32); p, q = Painter(weights, steady=.9), Painter(weights); y = np.clip(x.astype(int) + 2, 0, 255).astype(np.uint8)
    near = lambda u, v: np.abs(u.astype(int) - v).max() <= 1   # half precision rounds
    a = p(x, still); assert near(a, q(x)); b = p(y, still).astype(int); assert np.abs(b - a).mean() <= np.abs(q(y).astype(int) - a).mean() + .5; p.forget(0); assert near(p(y, still), q(y))
    with pytest.raises(ValueError, match="flow"): streetloom.make(cameras="front", device="cpu", neural=dict(weights=str(weights), steady=.5))
def test_a_network_by_name():
    from streetloom import plugins
    plugins.register("network", "upside", lambda v: -v)
    try: x = np.zeros((8, 8, 3), np.uint8); assert (Painter("upside")(x) == 255).all()
    finally: plugins.unregister("network", "upside")
    with pytest.raises(ValueError, match="natural"): Painter("naturl")
