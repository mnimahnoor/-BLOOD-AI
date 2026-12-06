
"""Stage 1: WBC classification using YOLOv8n-cls only."""

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from core import image_processing as ip
from core import model_loader as ml


MODEL_YOLO = "YOLOv8n-cls"
MODEL_CHOICES = [MODEL_YOLO]


@dataclass
class ClassificationResult:
    model_name: str
    top: List[Tuple[str, float]]

    @property
    def predicted(self):
        return self.top[0][0] if self.top else "Unknown"

    @property
    def confidence(self):
        return self.top[0][1] if self.top else 0.0


def _top_k(names, probs, k=5):
    """Return the highest probability class predictions."""

    order = np.argsort(probs)[::-1][:k]

    return [
        (str(names[i]), float(probs[i]))
        for i in order
    ]


def predict_yolo(img_rgb: np.ndarray):
    """Run YOLOv8 classification on an RGB image."""

    model = ml.load_yolo(
        "yolo_cls",
        expected_task="classify"
    )

    result = model.predict(
        source=ip.rgb_to_bgr(img_rgb),
        verbose=False
    )[0]

    if result.probs is None:
        raise RuntimeError(
            "YOLO classification model did not return probabilities."
        )

    probs = result.probs.data.detach().cpu().numpy()

    names = [
        result.names[i]
        for i in range(len(probs))
    ]

    predictions = _top_k(names, probs)

    if not predictions:
        raise RuntimeError(
            "No classification predictions were returned."
        )

    return ClassificationResult(
        model_name=MODEL_YOLO,
        top=predictions
    )


def run(img_rgb: np.ndarray, choice: str = MODEL_YOLO):
    """Main classification function used by the GUI."""

    if choice != MODEL_YOLO:
        raise ValueError(
            f"Unsupported classification model: {choice}"
        )

    result = predict_yolo(img_rgb)

    return [result], []
