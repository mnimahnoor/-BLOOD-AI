
"""BLOOD-AI Stage 1: four-class WBC classification.

Supports the two Stage 1 models documented in the BLOOD-AI working paper:
  1) Ultralytics YOLOv8n-cls (paper audit settings: 224 px, batch 32,
     max 20 epochs, seed 123, patience 5).
  2) PyTorch MobileNetV2 (ImageNet pretrained; frozen-head phase followed
     by fine-tuning; see the paper's MobileNetV2 protocol).

Expected dataset layout:
DATASET_ROOT/
  train/Eosinophil, train/Lymphocyte, train/Monocyte, train/Neutrophil
  val/Eosinophil,   val/Lymphocyte,   val/Monocyte,   val/Neutrophil
  test/Eosinophil,  test/Lymphocyte,  test/Monocyte,  test/Neutrophil

Run examples:
  python train_stage1.py --data "D:/BLOOD_AI/data/WBC" --model yolo
  python train_stage1.py --data "D:/BLOOD_AI/data/WBC" --model mobilenet
  python train_stage1.py --data "D:/BLOOD_AI/data/WBC" --model both
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

EXPECTED_CLASSES = ["Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil"]
SEED = 123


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


def validate_dataset(root: Path) -> None:
    if not root.exists():
        raise FileNotFoundError(f"Classification dataset folder not found: {root}")
    for split in ("train", "val", "test"):
        split_dir = root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing split folder: {split_dir}")
        found = sorted(p.name for p in split_dir.iterdir() if p.is_dir())
        if found != sorted(EXPECTED_CLASSES):
            raise ValueError(
                f"Class folders under {split_dir} are {found}; expected exactly "
                f"{EXPECTED_CLASSES}. Check spelling and folder structure."
            )
        for class_name in EXPECTED_CLASSES:
            class_dir = split_dir / class_name
            images = [p for p in class_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}]
            if not images:
                raise ValueError(f"No images found in {class_dir}")


def train_yolov8_cls(data_root: Path, output_root: Path) -> None:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install Ultralytics first: pip install ultralytics") from exc

    print("\n[Stage 1] Training YOLOv8n-cls")
    print(f"Dataset: {data_root}")
    model = YOLO("yolov8n-cls.pt")
    model.train(
        data=str(data_root),
        epochs=20,
        imgsz=224,
        batch=32,
        seed=SEED,
        patience=5,
        project=str(output_root),
        name="stage1_yolov8n_cls",
        exist_ok=True,
        pretrained=True,
        plots=True,
        verbose=True,
    )

    best_path = Path(model.trainer.best)
    print(f"\nBest YOLOv8n-cls checkpoint: {best_path}")
    if not best_path.exists():
        raise FileNotFoundError(f"Ultralytics did not create the expected best checkpoint: {best_path}")

    # Held-out test evaluation: do not use this split for training or tuning.
    best_model = YOLO(str(best_path))
    metrics = best_model.val(data=str(data_root), split="test", imgsz=224, plots=True)
    summary = {
        "model": "YOLOv8n-cls",
        "checkpoint": str(best_path.resolve()),
        "test_metrics": str(metrics),
        "class_order_expected": EXPECTED_CLASSES,
        "settings": {"epochs_max": 20, "imgsz": 224, "batch": 32, "seed": SEED, "patience": 5},
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "stage1_yolov8n_cls_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def train_mobilenet_v2(data_root: Path, output_root: Path) -> None:
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader
        from torchvision import datasets, models, transforms
        from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
    except ImportError as exc:
        raise RuntimeError(
            "MobileNetV2 requires PyTorch, torchvision and scikit-learn. "
            "Install with: pip install torch torchvision scikit-learn"
        ) from exc

    print("\n[Stage 1] Training MobileNetV2")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # 224x224 input and [-1, 1] normalization, matching the paper's description.
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(43.2),  # Keras-style rotation factor 0.12 translated to degrees.
        transforms.RandomAffine(degrees=0, scale=(0.90, 1.10)),
        transforms.ColorJitter(contrast=0.10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    train_ds = datasets.ImageFolder(data_root / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(data_root / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(data_root / "test", transform=eval_tf)
    if train_ds.classes != EXPECTED_CLASSES or val_ds.classes != EXPECTED_CLASSES or test_ds.classes != EXPECTED_CLASSES:
        raise ValueError(
            "ImageFolder class order mismatch. Expected alphabetical folder order: "
            f"{EXPECTED_CLASSES}; got train={train_ds.classes}, val={val_ds.classes}, test={test_ds.classes}"
        )

    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    try:
        weights = models.MobileNet_V2_Weights.DEFAULT
        model = models.mobilenet_v2(weights=weights)
    except Exception as exc:
        raise RuntimeError(
            "Could not load ImageNet-pretrained MobileNetV2 weights. Check internet access or "
            "download the torchvision weights before training."
        ) from exc

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(p=0.30), nn.Linear(in_features, len(EXPECTED_CLASSES)))
    model.to(device)
    criterion = nn.CrossEntropyLoss()

    def run_epoch(loader, optimizer=None):
        training = optimizer is not None
        model.train(training)
        total_loss, total_correct, total = 0.0, 0, 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                logits = model(images)
                loss = criterion(logits, labels)
                if training:
                    loss.backward()
                    optimizer.step()
            total_loss += loss.item() * labels.size(0)
            total_correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
        return total_loss / max(total, 1), total_correct / max(total, 1)

    output_root.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    best_state = None

    # Phase 1: freeze feature extractor and train the classifier head for 6 epochs.
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=1e-3)
    for epoch in range(1, 7):
        train_loss, train_acc = run_epoch(train_loader, optimizer)
        val_loss, val_acc = run_epoch(val_loader)
        print(f"Frozen phase {epoch}/6 | train loss {train_loss:.4f} acc {train_acc:.4f} | val loss {val_loss:.4f} acc {val_acc:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Phase 2: unfreeze the final MobileNetV2 feature blocks and fine-tune up to 10 epochs.
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    for block in list(model.features.children())[-7:]:
        for parameter in block.parameters():
            parameter.requires_grad = True
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-5)
    patience, bad_epochs = 3, 0
    for epoch in range(1, 11):
        train_loss, train_acc = run_epoch(train_loader, optimizer)
        val_loss, val_acc = run_epoch(val_loader)
        print(f"Fine-tune {epoch}/10 | train loss {train_loss:.4f} acc {train_acc:.4f} | val loss {val_loss:.4f} acc {val_acc:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print("Early stopping: validation loss did not improve for 3 epochs.")
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    checkpoint_path = output_root / "stage1_mobilenetv2_best.pth"
    torch.save({
        "model_state_dict": model.state_dict(),
        "class_names": EXPECTED_CLASSES,
        "input_size": 224,
        "normalization": {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
        "best_validation_loss": best_val_loss,
    }, checkpoint_path)

    # Final held-out test evaluation.
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            logits = model(images.to(device))
            y_pred.extend(logits.argmax(1).cpu().numpy().tolist())
            y_true.extend(labels.numpy().tolist())
    report = classification_report(y_true, y_pred, target_names=EXPECTED_CLASSES, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred).tolist()
    summary = {
        "model": "MobileNetV2",
        "checkpoint": str(checkpoint_path.resolve()),
        "test_accuracy": accuracy_score(y_true, y_pred),
        "classification_report": report,
        "confusion_matrix_true_rows_predicted_columns": matrix,
        "class_names": EXPECTED_CLASSES,
        "settings": {
            "image_size": 224,
            "batch_size": 32,
            "frozen_head_epochs": 6,
            "fine_tune_max_epochs": 10,
            "fine_tune_learning_rate": 1e-5,
            "frozen_learning_rate": 1e-3,
            "early_stopping_patience": 3,
            "dropout": 0.30,
            "seed": SEED,
        },
    }
    (output_root / "stage1_mobilenetv2_test_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("MobileNetV2 best checkpoint:", checkpoint_path)
    print("MobileNetV2 held-out test accuracy:", f"{summary['test_accuracy'] * 100:.2f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description="BLOOD-AI Stage 1 WBC classification training")
    parser.add_argument("--data", required=True, help="Root folder containing train, val and test class folders")
    parser.add_argument("--model", choices=["yolo", "mobilenet", "both"], default="both")
    parser.add_argument("--output", default="runs_stage1", help="Output directory for checkpoints and metrics")
    args = parser.parse_args()

    data_root = Path(args.data).expanduser().resolve()
    output_root = Path(args.output).expanduser().resolve()
    validate_dataset(data_root)
    set_seed(SEED)

    if args.model in ("yolo", "both"):
        train_yolov8_cls(data_root, output_root)
    if args.model in ("mobilenet", "both"):
        train_mobilenet_v2(data_root, output_root)

    print("\nStage 1 training workflow finished.")
    print("Outputs:", output_root)


if __name__ == "__main__":
    main()
