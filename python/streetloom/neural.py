"""Neural rendering: a small network repaints the camera pictures so that they look more like those of a real camera.

    env = streetloom.make(neural="natural")                        # obs["neural"]: shape and type of obs["rgb"], which stays as it was
    env = streetloom.make(neural=dict(weights="natural", amount=.7, steady=.8), outputs=("rgb", "flow"))
    env = streetloom.make(neural="mine.pth")                       # a file of weights, a network in one of the formats of streetloom.models (.onnx, .engine, ...), or any function: (n, 3, h, w) float in [-1, 1] in, the same out

Names in WEIGHTS are downloaded the first time (25 MB each):
  natural     calm colours close to those of a modern camera; the best place to start
  cityscapes  the greenish, flat look of the Cityscapes dataset
  vistas      strong colours like phone and dashcam pictures; bright lines can bleed

Everything else in `obs` still fits: the network changes colours and surfaces, not where things are. Each picture is painted on its own, so fine detail may flicker;
`steady` carries the change along with the motion of the picture, which calms it, and needs the output "flow".
Needs PyTorch, and a GPU to be fast. The weights are those of HyPER-GAN (https://github.com/stefanos50/HyPER-GAN, MIT licence, Stefanos Pasios and Nikos Nikolaidis), whose network
this repeats; files that you train with that project work too.
"""
import os
import numpy as np

_SOURCE = "https://api.github.com/repos/stefanos50/HyPER-GAN/git/blobs/"
WEIGHTS = {"natural": ("495a75be00c995b7c4d3b1570f0d493a55fad193", "dfab98518aa576e4ebe513c25a7933c41a5f230a09aa7ee39a07434a4e0344b8"), "cityscapes": ("17b938640b2d38696b356a6a656613cfac5fb38e", "db535f7b34b722dc83a9d02db5d86dd59530c06d7eb77b96c8455c9aa14d0185"), "vistas": ("c925eee1b8f4d63b4285a630d5b60bbc86ba41d6", "1b1dc321068af189d5834fb14b703447e67a7da954f35aa1651681ffc4418412")}
def download(name, quiet=False):
    """The file with the weights called `name`, fetched the first time."""
    from .assets import fetch, home
    blob, sha = WEIGHTS[name]; return fetch(_SOURCE + blob, os.path.join(home(), "weights", name + ".pth"), 24700258, sha, {"Accept": "application/vnd.github.raw"}, quiet)

def _network(wide):
    from torch import cat, nn
    def block(c): return nn.Sequential(nn.Conv2d(c, c, 3, 1, 1), nn.InstanceNorm2d(c), nn.ReLU(True), nn.Conv2d(c, c, 3, 1, 1), nn.InstanceNorm2d(c))
    class Around(nn.Module):
        def __init__(self, c): super().__init__(); self.block = block(c)
        def forward(self, x): return x + self.block(x)
    def down(a, b, norm=True): return nn.Sequential(nn.Conv2d(a, b, 4, 2, 1), *([nn.InstanceNorm2d(b)] if norm else []), nn.ReLU(True))
    def up(a, b): return nn.Sequential(nn.ConvTranspose2d(a, b, 4, 2, 1), nn.InstanceNorm2d(b), nn.ReLU(True))
    class Net(nn.Module):       # the names are those in the files
        def __init__(self, c):
            super().__init__(); self.enc1, self.enc2, self.enc3 = down(3, c, False), down(c, 2 * c), down(2 * c, 4 * c); self.middle = nn.Sequential(*(Around(4 * c) for _ in range(4)))
            self.dec3, self.dec2, self.dec1 = up(4 * c, 2 * c), up(4 * c, c), nn.Sequential(nn.ConvTranspose2d(2 * c, 3, 4, 2, 1), nn.Tanh())
        def forward(self, x): a = self.enc1(x); b = self.enc2(a); d = self.dec3(self.middle(self.enc3(b))); return self.dec1(cat([self.dec2(cat([d, b], 1)), a], 1))
    return Net(wide)

class Painter:
    """`weights`: a name from WEIGHTS or of a plugin, a file, or a function as above. `amount`: 1 takes what the network makes, less mixes the original in. `steady`: 0 paints each picture on its own, up to 1
    keeps more of what was painted before, where the picture did not change. `half`: half precision on the GPU, twice as fast."""
    def __init__(self, weights, amount=1., steady=0., half=True, device=None):
        try: import torch
        except ImportError: raise ImportError("neural rendering needs PyTorch: see https://pytorch.org") from None
        self.torch, self.amount, self.steady = torch, float(amount), float(steady); self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu")); self.kind = torch.float16 if half and self.device.type == "cuda" else torch.float32; self._past = {}
        if not 0 <= self.amount <= 1: raise ValueError("amount must be between 0 and 1")
        if not 0 <= self.steady < 1: raise ValueError("steady must be at least 0 and below 1")
        if isinstance(weights, str) and not os.path.isfile(weights):
            from . import plugins; name = weights; weights = plugins.get("network", name) if name in plugins.names("network") or not os.path.splitext(name)[1] else name
            if isinstance(weights, tuple): weights = download(name)
        from . import models
        if isinstance(weights, str) and models.kind(weights):      # a whole network, not only its numbers
            self.net = models.load(weights, self.device.type); self.kind = torch.float32; return
        if callable(weights): self.net = weights; return
        state = torch.load(weights, map_location="cpu", weights_only=True); state = state.get("state_dict", state)      # only numbers, no code
        try: net = _network(state["enc1.0.weight"].shape[0]); net.load_state_dict(state)
        except (KeyError, RuntimeError, AttributeError) as e: raise ValueError(f"{weights} does not hold the weights of this network") from e
        self.net = net.eval().requires_grad_(False).to(self.device, self.kind, memory_format=torch.channels_last)
    def forget(self, world=None):
        """What `steady` remembers of a world that starts again, or of all."""
        self._past = {} if world is None else {k: v for k, v in self._past.items() if k[0] != world}
    def _calm(self, key, p, change, flow):
        """`change` mixed with that of the picture before, moved to where its points are now."""
        t = self.torch; h, w = p.shape[-2:]
        if key in self._past:
            old, was = self._past[key]; f = flow.to(self.device).to(t.float32); y, x = t.meshgrid(t.arange(h, device=self.device, dtype=t.float32), t.arange(w, device=self.device, dtype=t.float32), indexing="ij")
            at = t.stack([((x - f[..., 0]) * 2 + 1) / w - 1, ((y - f[..., 1]) * 2 + 1) / h - 1], -1)[None]; move = lambda v: t.nn.functional.grid_sample(v.float(), at, padding_mode="border", align_corners=False)
            keep = self.steady * t.exp(-(p.float() - move(old)).abs().mean(1, keepdim=True) / .06) * (at.abs().amax(-1) <= 1)[:, None]; change = change + ((move(was) - change.float()) * keep).to(change.dtype)
        self._past[key] = p.clone(), change; return change
    def __call__(self, rgb, flow=None, camera=0):
        """Pictures (..., h, w, 3) uint8, array or tensor, in; the same kind out. One after the other, which keeps the memory small. `flow`: as in `obs`, for `steady`; the first axis of `rgb` is then the world."""
        t = self.torch; there = isinstance(rgb, t.Tensor); x = rgb if there else t.from_numpy(np.array(rgb)); h, w = x.shape[-3:-1]; flat = x.reshape(-1, h, w, 3); out = t.empty_like(flat); calm = self.steady > 0 and flow is not None
        if calm: flow = (flow if isinstance(flow, t.Tensor) else t.from_numpy(np.array(flow))).reshape(-1, h, w, 2); each = len(flat) // x.shape[0]
        with t.inference_mode():
            for i, p in enumerate(flat):
                p = p.to(self.device).permute(2, 0, 1)[None].to(self.kind) / 127.5 - 1; q = t.nn.functional.pad(p, (0, -w % 8, 0, -h % 8), "replicate").contiguous(memory_format=t.channels_last)
                q = self.net(q)[..., :h, :w]
                if calm: q = p + self._calm((i // each, camera, i % each), p, q - p, flow[i])
                q = p + (q - p) * self.amount if self.amount < 1 else q; out[i] = ((q.float() + 1) * 127.5 + .5).clamp(0, 255)[0].permute(1, 2, 0).to(t.uint8)
        out = out.reshape(x.shape); return out if there else out.numpy()
