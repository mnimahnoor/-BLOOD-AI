
"""
BLOOD-AI Pipeline
Stage 1: WBC Classification
Stage 2: Blood Cell Detection
Stage 3: RBC Semantic Segmentation

Uses:
    core/model_loader.py
    core/segmentation.py
"""

from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

import config
from core import model_loader


class BloodAI:

    def __init__(self):
        self.stage1 = None
        self.stage2 = None
        self.stage3 = None
        self.errors = {}

        self._load()

    def _load(self):

        # Stage 1: YOLO Classification
        try:
            self.stage1 = model_loader.load_yolo(
                "yolo_cls",
                expected_task="classify"
            )
        except Exception as exc:
            self.errors["stage1_yolo"] = str(exc)

        # Stage 1: MobileNetV2
        try:
            self.mobilenet = model_loader.load_mobilenet()
        except Exception as exc:
            self.mobilenet = None
            self.errors["stage1_mobilenet"] = str(exc)

        # Stage 2: YOLO Detection
        try:
            self.stage2 = model_loader.load_yolo(
                "yolo_det",
                expected_task="detect"
            )
        except Exception as exc:
            self.errors["stage2"] = str(exc)

        # Stage 3: U-Net
        try:
            self.stage3 = model_loader.load_unet()
        except Exception as exc:
            self.errors["stage3"] = str(exc)

    def status(self):

        return {
            "stage1_yolo": self.stage1 is not None,
            "stage1_mobilenet": self.mobilenet is not None,
            "stage2": self.stage2 is not None,
            "stage3": self.stage3 is not None,
            "errors": self.errors.copy()
        }

    def run(
        self,
        pil_img: Image.Image,
        conf: float = 0.25,
        threshold: float = 0.5
    ):

        if not isinstance(pil_img, Image.Image):
            raise TypeError("Input must be a PIL Image.")

        pil_img = pil_img.convert("RGB")

        img_rgb = np.asarray(pil_img)

        out = {}

        # ---------------------------------
        # Stage 1: YOLO Classification
        # ---------------------------------
        if self.stage1 is not None:

            try:
                prediction = self.stage1.predict(
                    source=pil_img,
                    verbose=False
                )

                out["stage1_yolo"] = prediction

            except Exception as exc:
                self.errors["stage1_yolo_inference"] = str(exc)

        # ---------------------------------
        # Stage 1: MobileNetV2
        # ---------------------------------
        if self.mobilenet is not None:

            try:
                from core import classification

                out["stage1_mobilenet"] = classification.predict_mobilenet(
                    img_rgb
                )

            except Exception as exc:
                self.errors["stage1_mobilenet_inference"] = str(exc)

        # ---------------------------------
        # Stage 2: YOLO Detection
        # ---------------------------------
        if self.stage2 is not None:

            try:
                prediction = self.stage2.predict(
                    source=pil_img,
                    conf=conf,
                    verbose=False
                )

                out["stage2"] = prediction

            except Exception as exc:
                self.errors["stage2_inference"] = str(exc)

        # ---------------------------------
        # Stage 3: RBC Segmentation
        # ---------------------------------
        if self.stage3 is not None:

            try:
                from core.segmentation import segment

                result = segment(
                    img_rgb,
                    threshold=threshold
                )

                out["stage3"] = {
                    "mask": result.mask,
                    "overlay": result.overlay,
                    "comparison": result.comparison,
                    "coverage_pct": result.coverage_pct,
                    "regions": result.n_regions,
                    "metrics": result.metrics,
                    "notes": result.notes
                }

            except Exception as exc:
                self.errors["stage3_inference"] = str(exc)

        out["errors"] = self.errors.copy()

        return out


if __name__ == "__main__":

    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m core.blood_ai_pipeline <image>")
        sys.exit(1)

    image_path = Path(sys.argv[1])

    if not image_path.is_file():
        print(f"Image not found: {image_path}")
        sys.exit(1)

    ai = BloodAI()

    print("\nMODEL STATUS")
    print(ai.status())

    image = Image.open(image_path).convert("RGB")

    result = ai.run(image)

    print("\nPIPELINE RESULTS")

    for key, value in result.items():

        if key == "errors":
            continue

        print(f"{key}: Available prediction generated")

    if "stage3" in result:

        mask = Image.fromarray(result["stage3"]["mask"])
        overlay = Image.fromarray(result["stage3"]["overlay"])

        mask.save(image_path.with_name(
            image_path.stem + "_stage3_mask.png"
        ))

        overlay.save(image_path.with_name(
            image_path.stem + "_stage3_overlay.png"
        ))

        print(
            "RBC coverage:",
            f"{result['stage3']['coverage_pct']:.2f}%"
        )

    if result["errors"]:
        print("\nMODEL ERRORS:")
        for key, error in result["errors"].items():
            print(f"{key}: {error}")
