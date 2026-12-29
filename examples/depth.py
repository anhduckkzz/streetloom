"""Lets a network guess depth from one picture and compares it with the exact depth.

    pip install torch transformers
    python examples/depth.py                    # downloads Depth Anything V2, small, metres outdoors (99 MB, Apache 2.0) the first time
    python examples/depth.py --picture depth.png
"""
import argparse, numpy as np, torch, streetloom
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0]); a.add_argument("--model", default="depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf", help="any depth model of transformers that answers in metres"); a.add_argument("--picture", help="write the camera, the exact and the guessed depth here"); a = a.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; ready = AutoImageProcessor.from_pretrained(a.model); net = AutoModelForDepthEstimation.from_pretrained(a.model).eval().to(dev); all_, scaled, show = [], [], None
    with streetloom.make(worlds=2, cameras="front", width=1280, height=720, outputs=("rgb", "depth"), scenario="all", device="cpu") as env:
        env.reset(seed=0)
        for step in range(400):
            obs = env.step(images=step % 20 == 19)[0]
            if step % 20 != 19: continue
            for rgb, true in zip(obs["rgb"][:, 0], obs["depth"][:, 0]):
                with torch.no_grad(): out = net(**ready(images=rgb.copy(), return_tensors="pt").to(dev))
                said = ready.post_process_depth_estimation(out, target_sizes=[true.shape])[0]["predicted_depth"].cpu().numpy()
                near = (true > 1) & (true < 80); t, p = true[near], said[near].clip(.1); all_.append((np.abs(p - t) / t, np.maximum(p / t, t / p) < 1.25)); p = p * np.median(t / p); scaled.append((np.abs(p - t) / t, np.maximum(p / t, t / p) < 1.25)); show = rgb.copy(), true.copy(), said
    print("up to 80 m             error   within 25 %")
    for name, v in (("as it comes", all_), ("scaled to fit", scaled)): print(f"{name:<20} {100 * np.mean([e.mean() for e, _ in v]):6.1f} % {100 * np.mean([g.mean() for _, g in v]):8.1f} %")
    if a.picture:
        from PIL import Image
        def grey(d): return np.repeat((255 * (1 - np.log(np.where(d > 0, d, 1e4).clip(2, 80) / 2) / np.log(40))).astype(np.uint8)[..., None], 3, 2)
        Image.fromarray(np.hstack([show[0], grey(show[1]), grey(show[2])])).save(a.picture)
