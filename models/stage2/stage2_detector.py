"""
BLOOD-AI Stage 2: object detection (YOLO best.pt).

Usage:
    from stage2_detector import load_stage2, predict_stage2
    det = load_stage2("models/stage2")                     # finds best.pt (or any .pt)
    result = predict_stage2(det, Image.open("smear.png"))  # dict with boxes + annotated image
"""
from pathlib import Path

import numpy as np
from PIL import Image


def load_stage2(path):
    """`path` may be the .pt file or the folder that contains it (best.pt is preferred)."""
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise RuntimeError("ultralytics is not installed (pip install ultralytics).") from e

    p = Path(path)
    if p.is_dir():
        files = sorted(p.glob("*.pt"))
        if not files:
            raise FileNotFoundError(f"No .pt file in {p}")
        best = [f for f in files if f.name.lower() == "best.pt"]
        p = best[0] if best else files[0]
    if not p.exists():
        raise FileNotFoundError(f"Stage 2 model not found: {p}")
    model = YOLO(str(p))
    model.model_path = p
    return model


def predict_stage2(model, pil_img, conf=0.25, iou=0.45, imgsz=None):
    """Returns {'detections': [...], 'counts': {...}, 'annotated': PIL.Image}."""
    kwargs = dict(conf=conf, iou=iou, verbose=False)
    if imgsz:
        kwargs["imgsz"] = imgsz
    r = model.predict(pil_img.convert("RGB"), **kwargs)[0]

    dets, counts = [], {}
    if r.boxes is not None and len(r.boxes):
        xyxy = r.boxes.xyxy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        cf = r.boxes.conf.cpu().numpy()
        for b, c, s in zip(xyxy, cls, cf):
            name = r.names[int(c)]
            dets.append({
                "label": name,
                "confidence": float(s),
                "box": [float(v) for v in b],   # x1, y1, x2, y2 in original-image pixels
            })
            counts[name] = counts.get(name, 0) + 1

    annotated = Image.fromarray(np.asarray(r.plot())[..., ::-1])  # BGR -> RGB
    return {"detections": dets, "counts": counts, "annotated": annotated}


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python stage2_detector.py <models/stage2 folder or best.pt> <image>")
        sys.exit(1)
    m = load_stage2(sys.argv[1])
    out = predict_stage2(m, Image.open(sys.argv[2]))
    print("Detections:", len(out["detections"]), out["counts"])
    save = Path(sys.argv[2]).with_name(Path(sys.argv[2]).stem + "_stage2.png")
    out["annotated"].save(save)
    print("Saved:", save)
