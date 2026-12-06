"""
core/detection.py - Stage 2: YOLOv8 detection of WBC, RBC and Platelets.

Class names come from the checkpoint itself (model.names), never from a hard-coded list.
The 'touches_edge' column marks boxes that touch the image border. Your audit found that all 561
unmatched predictions touched the border, so this column lets you inspect that effect.
"""
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd

from core import image_processing as ip
from core import model_loader as ml

_COLORS = {"wbc": (220, 38, 38), "rbc": (37, 99, 235), "platelets": (22, 163, 74), "platelet": (22, 163, 74)}
_FALLBACK = [(234, 88, 12), (147, 51, 234), (13, 148, 136), (202, 138, 4)]


@dataclass
class DetectionResult:
    annotated: np.ndarray
    detections: pd.DataFrame
    counts: pd.DataFrame
    settings: str


def _color_for(name: str, idx: int) -> Tuple[int, int, int]:
    return _COLORS.get(name.lower(), _FALLBACK[idx % len(_FALLBACK)])


def detect(img_rgb: np.ndarray, conf: float, iou: float, imgsz: int,
           edge_margin: int = 2, show_labels: bool = True) -> DetectionResult:
    model = ml.load_yolo("yolo_det", expected_task="detect")
    result = model.predict(source=ip.rgb_to_bgr(img_rgb), conf=float(conf), iou=float(iou),
                           imgsz=int(imgsz), verbose=False)[0]

    h, w = img_rgb.shape[:2]
    names = result.names
    xyxy = result.boxes.xyxy.detach().cpu().numpy() if len(result.boxes) else np.zeros((0, 4))
    confs = result.boxes.conf.detach().cpu().numpy() if len(result.boxes) else np.zeros((0,))
    clses = result.boxes.cls.detach().cpu().numpy().astype(int) if len(result.boxes) else np.zeros((0,), dtype=int)

    rows = []
    for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clses):
        touches = bool(x1 <= edge_margin or y1 <= edge_margin or x2 >= w - 1 - edge_margin or y2 >= h - 1 - edge_margin)
        rows.append({"class": names[int(k)], "confidence": round(float(c), 4),
                     "x1": round(float(x1), 1), "y1": round(float(y1), 1),
                     "x2": round(float(x2), 1), "y2": round(float(y2), 1), "touches_edge": touches})
    det = pd.DataFrame(rows, columns=["class", "confidence", "x1", "y1", "x2", "y2", "touches_edge"])

    labels = [f"{r['class']} {r['confidence']:.2f}" for r in rows]
    colors = [_color_for(r["class"], i) for i, r in enumerate(rows)]
    annotated = ip.draw_boxes(img_rgb, xyxy, labels, colors, show_labels=show_labels)

    count_rows = []
    for idx in sorted(names):
        cname = names[idx]
        sub = det[det["class"] == cname]
        count_rows.append({"Class": cname, "Detected": int(len(sub)),
                           "Excluding edge-touching": int((~sub["touches_edge"]).sum())})
    counts = pd.DataFrame(count_rows)
    counts.loc[len(counts)] = ["Total", int(counts["Detected"].sum()), int(counts["Excluding edge-touching"].sum())]

    settings = f"conf={conf}, IoU={iou}, imgsz={int(imgsz)}"
    return DetectionResult(annotated, det, counts, settings)
