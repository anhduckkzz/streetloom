"""Lets a network that was trained on real photographs find cars and people in the simulator, and compares it with the exact answer.

    pip install torch torchvision
    python examples/segmentation.py             # torchvision downloads DeepLabV3 (233 MB) unless it is there already
"""
import numpy as np, torch, streetloom
from torchvision.models.segmentation import deeplabv3_resnet101, DeepLabV3_ResNet101_Weights

GROUPS = {"person": (15, (12, 13)), "car, truck, bus": ((7, 6), (14, 15, 16)), "bicycle": (2, (19,)), "motorcycle": (14, (18,))}      # its classes, and ours in `semantic`
if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"; net = deeplabv3_resnet101(weights=DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1).eval().to(dev); both = {k: [0, 0] for k in GROUPS}
    mean, std = torch.tensor([.485, .456, .406], device=dev)[:, None, None], torch.tensor([.229, .224, .225], device=dev)[:, None, None]
    with streetloom.make(worlds=2, cameras="front", width=960, height=540, outputs=("rgb", "semantic", "depth"), scenario="all", device="cpu") as env:
        env.reset(seed=0)
        for step in range(400):
            obs = env.step(images=step % 20 == 19)[0]
            if step % 20 != 19: continue
            with torch.no_grad(): said = net((torch.from_numpy(obs["rgb"][:, 0].copy()).to(dev).permute(0, 3, 1, 2) / 255. - mean) / std)["out"].argmax(1).cpu().numpy()
            near = (obs["depth"][:, 0] > 0) & (obs["depth"][:, 0] < 40)      # what is far away is only a few pixels wide
            for k, (theirs, ours) in GROUPS.items():
                p, q = np.isin(said, theirs) & near, np.isin(obs["semantic"][:, 0], ours) & near; both[k][0] += (p & q).sum(); both[k][1] += (p | q).sum()
    for k, (i, u) in both.items(): print(f"{k:<16} IoU {i / max(u, 1):.2f}")
