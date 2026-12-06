"""
BLOOD-AI Stage 1: image classification.
Supports both models you trained:
  - YOLOv8n-cls  (.pt)   -> needs `ultralytics`
  - MobileNetV2  (.pth)  -> needs `torch` + `torchvision`

Usage:
    from stage1_classifier import load_stage1, predict_stage1
    s1 = load_stage1("models/stage1")          # finds the .pt and .pth automatically
    result = predict_stage1(s1, Image.open("smear.png"))
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _torch_load(path, device="cpu"):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _class_names_from_ckpt(ckpt, n):
    if isinstance(ckpt, dict):
        for key in ("class_names", "classes", "names", "labels"):
            v = ckpt.get(key)
            if isinstance(v, (list, tuple)) and len(v) == n:
                return list(v)
            if isinstance(v, dict) and len(v) == n:
                return [v[k] for k in sorted(v, key=lambda z: int(z))]
        v = ckpt.get("idx_to_class")
        if isinstance(v, dict) and len(v) == n:
            return [v[k] for k in sorted(v, key=lambda z: int(z))]
        v = ckpt.get("class_to_idx")
        if isinstance(v, dict) and len(v) == n:
            return [k for k, _ in sorted(v.items(), key=lambda kv: kv[1])]
    return [f"class_{i}" for i in range(n)]


# ------------------------------------------------------------------ YOLOv8n-cls
def load_yolo_cls(path):
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise RuntimeError("ultralytics is not installed (pip install ultralytics).") from e
    return YOLO(str(path))


def predict_yolo_cls(model, pil_img):
    r = model.predict(pil_img.convert("RGB"), verbose=False)[0]
    probs = r.probs.data.cpu().numpy()
    names = [r.names[i] for i in range(len(probs))]
    top = int(np.argmax(probs))
    return {
        "model": "YOLOv8n-cls",
        "label": names[top],
        "confidence": float(probs[top]),
        "probabilities": {n: float(p) for n, p in zip(names, probs)},
    }


# ------------------------------------------------------------------ MobileNetV2
def load_mobilenet(path, device="cpu", class_names=None, img_size=224):
    import torchvision

    ckpt = _torch_load(path, device)

    # Whole pickled model
    if isinstance(ckpt, nn.Module):
        model = ckpt.to(device).eval()
        n = None
        for m in reversed(list(model.modules())):
            if isinstance(m, nn.Linear):
                n = m.out_features
                break
        names = class_names or [f"class_{i}" for i in range(n or 0)]
        model.class_names = names
        model.img_size = img_size
        return model

    # state_dict (raw or wrapped)
    state = ckpt
    if isinstance(ckpt, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                state = ckpt[key]
                break
    state = {k.replace("module.", "", 1): v for k, v in state.items()}

    # number of classes = out_features of the last linear layer
    w_key = "classifier.1.weight"
    if w_key not in state:
        cands = [k for k in state if k.endswith("weight") and state[k].ndim == 2]
        if not cands:
            raise KeyError(f"Could not find the classifier layer. Keys: {list(state)[-5:]}")
        w_key = cands[-1]
    n = state[w_key].shape[0]

    model = torchvision.models.mobilenet_v2(weights=None)
    in_f = model.classifier[1].in_features
    if w_key == "classifier.1.weight":
        model.classifier[1] = nn.Linear(in_f, n)
    else:
        # custom head: rebuild with a matching Sequential if keys differ
        raise KeyError(
            f"Unexpected classifier layout ('{w_key}'). Send me the training code of this model."
        )
    model.load_state_dict(state)
    model.to(device).eval()
    model.class_names = class_names or _class_names_from_ckpt(ckpt, n)
    model.img_size = int(ckpt.get("img_size", img_size)) if isinstance(ckpt, dict) else img_size
    return model


@torch.no_grad()
def predict_mobilenet(model, pil_img, device="cpu"):
    s = getattr(model, "img_size", 224)
    x = np.asarray(
        pil_img.convert("RGB").resize((s, s), Image.Resampling.BILINEAR), dtype=np.float32
    ) / 255.0
    x = (x - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32)
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(device)
    probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
    names = model.class_names
    top = int(np.argmax(probs))
    return {
        "model": "MobileNetV2",
        "label": names[top],
        "confidence": float(probs[top]),
        "probabilities": {n: float(p) for n, p in zip(names, probs)},
    }


# ------------------------------------------------------------------ folder helper
def load_stage1(folder, device="cpu", class_names=None):
    """Load whatever Stage 1 models are in the folder. Returns dict with 'yolo' and/or 'mobilenet'."""
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    out = {"device": device}
    for p in sorted(folder.glob("*.pt")):
        try:
            out["yolo"] = load_yolo_cls(p)
            out["yolo_path"] = p
            break
        except Exception as e:  # keep going, report later
            out["yolo_error"] = f"{p.name}: {e}"
    for p in sorted(folder.glob("*.pth")):
        try:
            out["mobilenet"] = load_mobilenet(p, device, class_names)
            out["mobilenet_path"] = p
            break
        except Exception as e:
            out["mobilenet_error"] = f"{p.name}: {e}"
    if "yolo" not in out and "mobilenet" not in out:
        raise RuntimeError(f"No Stage 1 model could be loaded from {folder}. Details: {out}")
    return out


def predict_stage1(models, pil_img):
    """Run every loaded Stage 1 model. Returns a list of result dicts."""
    results = []
    if "yolo" in models:
        results.append(predict_yolo_cls(models["yolo"], pil_img))
    if "mobilenet" in models:
        results.append(predict_mobilenet(models["mobilenet"], pil_img, models["device"]))
    return results


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python stage1_classifier.py <models/stage1 folder> <image>")
        sys.exit(1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = load_stage1(sys.argv[1], dev)
    for r in predict_stage1(m, Image.open(sys.argv[2])):
        print(r["model"], "->", r["label"], f"{r['confidence']:.1%}")
