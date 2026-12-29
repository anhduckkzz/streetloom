"""Writes a dataset with YOLO labels, trains a detector on it with Ultralytics and tells how good it became on scenes it has not seen.

    pip install ultralytics                     # its licence is AGPL-3.0
    python examples/yolo.py                     # starts from yolo11n.pt, which Ultralytics downloads (5 MB)
    python examples/yolo.py --model yolo11n.yaml --epochs 40       # starts from nothing, without a download
    python examples/yolo.py --masks --model yolo11n-seg.pt         # outlines instead of boxes
"""
import argparse, os
import streetloom

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("folder", nargs="?", default="yolo_run"); a.add_argument("--model", default="yolo11n.pt"); a.add_argument("--frames", type=int, default=1200); a.add_argument("--epochs", type=int, default=20); a.add_argument("--size", type=int, default=640); a.add_argument("--masks", action="store_true"); a = a.parse_args()
    data = os.path.abspath(os.path.join(a.folder, "data"))
    if not os.path.exists(data):
        # 8 worlds, a new scene every 10 seconds, a picture every second; whole scenes go to training or to validation
        env = streetloom.make(worlds=8, cameras="front", width=960, height=544, outputs=streetloom.dataset.OUTPUTS, scenario="all", weather="random", max_steps=200, device="cpu")
        with streetloom.Dataset(data, env, formats=("yolo_seg" if a.masks else "yolo", "coco"), every=20, val=.2) as d:
            env.reset(seed=0)
            for _ in range(a.frames // 8 * 20): d.step()
        env.close()
    from ultralytics import YOLO
    model = YOLO(a.model); model.train(data=os.path.join(data, "data.yaml"), epochs=a.epochs, imgsz=a.size, project=os.path.abspath(a.folder), name="train", exist_ok=True, amp=False, workers=2)
    r = model.val(data=os.path.join(data, "data.yaml"), imgsz=a.size, project=os.path.abspath(a.folder), name="val", exist_ok=True, workers=2); print(f"mAP50 {r.box.map50:.3f}, mAP50-95 {r.box.map:.3f}")
    for i, n in r.names.items():
        if i in r.box.ap_class_index: print(f"  {n:<14} {r.box.ap50[list(r.box.ap_class_index).index(i)]:.3f}")
