"""BLOOD-AI Stage 2: YOLOv8n blood-cell object detection.

Paper-recorded configuration:
  - Classes: 0=WBC, 1=RBC, 2=Platelets
  - Dataset: 881 train / 252 val / 126 test images
  - Pretrained YOLOv8n initialization
  - 100 epochs, batch 16, image size 640
  - Seed 42, early-stopping patience 20

Expected YOLO dataset:
DATASET_ROOT/
  data.yaml
  images/train, images/val, images/test
  labels/train, labels/val, labels/test

Run:
  python train_stage2.py --data "D:/BLOOD_AI/Detection/data.yaml"

The script checks the YAML class mapping and split paths before training.
It evaluates the best checkpoint on the untouched test split after training.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import yaml

EXPECTED_NAMES = ["WBC", "RBC", "Platelets"]
SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def resolve_split(base: Path, split_value: str) -> Path:
    candidate = Path(split_value)
    return candidate.resolve() if candidate.is_absolute() else (base / candidate).resolve()


def validate_detection_yaml(yaml_path: Path) -> dict:
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Detection YAML not found: {yaml_path}")

    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("data.yaml must contain a YAML mapping.")

    names = cfg.get("names")
    if isinstance(names, dict):
        ordered_names = [names[i] if i in names else names[str(i)] for i in range(len(names))]
    elif isinstance(names, list):
        ordered_names = names
    else:
        raise ValueError("data.yaml must define names as a list or indexed dictionary.")

    if ordered_names != EXPECTED_NAMES:
        raise ValueError(
            "Class order mismatch. The research paper records 0=WBC, 1=RBC, 2=Platelets. "
            f"Your YAML currently has {ordered_names}. Do not change label IDs blindly; "
            "verify the label files before correcting the YAML."
        )

    if int(cfg.get("nc", len(ordered_names))) != 3:
        raise ValueError(f"Expected nc: 3, found nc: {cfg.get('nc')}")

    dataset_root_value = cfg.get("path")
    if dataset_root_value:
        dataset_root = Path(dataset_root_value)
        if not dataset_root.is_absolute():
            dataset_root = (yaml_path.parent / dataset_root).resolve()
    else:
        dataset_root = yaml_path.parent.resolve()

    for split in ("train", "val", "test"):
        if split not in cfg:
            raise ValueError(f"data.yaml is missing the '{split}' split.")
        split_path = resolve_split(dataset_root, str(cfg[split]))
        if not split_path.exists():
            raise FileNotFoundError(f"The {split} image path does not exist: {split_path}")
        image_count = sum(1 for p in split_path.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})
        if image_count == 0:
            raise ValueError(f"No images found in {split_path}")
        print(f"{split}: {image_count} images -> {split_path}")

    print("Verified class mapping:")
    for index, name in enumerate(ordered_names):
        print(f"  {index}: {name}")
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="BLOOD-AI Stage 2 YOLOv8n detection training")
    parser.add_argument("--data", required=True, help="Path to the detection data.yaml")
    parser.add_argument("--output", default="runs_stage2", help="Output directory for training runs and metrics")
    parser.add_argument("--device", default=None, help="Device: 0 for first CUDA GPU, cpu for CPU; default auto")
    args = parser.parse_args()

    yaml_path = Path(args.data).expanduser().resolve()
    output_root = Path(args.output).expanduser().resolve()
    validate_detection_yaml(yaml_path)
    set_seed(SEED)

    try:
        import torch
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install dependencies first: pip install ultralytics torch pyyaml") from exc

    if args.device is not None:
        device = args.device
    else:
        device = 0 if torch.cuda.is_available() else "cpu"

    print("\n[Stage 2] Starting YOLOv8n training")
    print("Device:", device)
    print("Data YAML:", yaml_path)

    model = YOLO("yolov8n.pt")  # pretrained initialization, as recorded in the paper
    model.train(
        data=str(yaml_path),
        epochs=100,
        imgsz=640,
        batch=16,
        device=device,
        seed=SEED,
        patience=20,
        pretrained=True,
        val=True,
        project=str(output_root),
        name="stage2_yolov8n_blood_cells",
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    best_path = Path(model.trainer.best)
    last_path = Path(model.trainer.last)
    if not best_path.is_file():
        raise FileNotFoundError(f"Best checkpoint was not created: {best_path}")

    print("\nBest checkpoint:", best_path)
    print("Last checkpoint:", last_path)

    # Final held-out test evaluation only after model selection on validation.
    best_model = YOLO(str(best_path))
    test_metrics = best_model.val(
        data=str(yaml_path),
        split="test",
        imgsz=640,
        plots=True,
        project=str(output_root),
        name="stage2_test_evaluation",
        exist_ok=True,
    )

    summary = {
        "model": "YOLOv8n",
        "best_checkpoint": str(best_path.resolve()),
        "last_checkpoint": str(last_path.resolve()),
        "data_yaml": str(yaml_path),
        "class_mapping": {"0": "WBC", "1": "RBC", "2": "Platelets"},
        "training_settings": {
            "epochs_max": 100,
            "batch": 16,
            "imgsz": 640,
            "seed": SEED,
            "patience": 20,
            "pretrained": True,
            "device": str(device),
        },
        "test_metrics": str(test_metrics),
        "paper_reference_validation_metrics": {
            "precision": 0.9706,
            "recall": 0.9516,
            "mAP50": 0.9858,
            "mAP50_95": 0.8674,
            "note": "These are the previously recorded validation metrics, not guaranteed results of a new training run.",
        },
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "stage2_training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nStage 2 training and held-out test evaluation finished.")
    print("Summary:", output_root / "stage2_training_summary.json")


if __name__ == "__main__":
    main()
