
"""
BLOOD-AI Model Loader

Stage 1: YOLOv8 Classification
Stage 2: YOLOv8 Object Detection
Stage 3: U-Net RBC Semantic Segmentation

Loads real trained checkpoints only.
MobileNetV2 has been removed.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import config


# ============================================================
# EXCEPTIONS AND STATUS
# ============================================================

class ModelUnavailable(Exception):
    """Raised when a trained model cannot be loaded."""


@dataclass
class ModelStatus:
    key: str
    label: str
    available: bool
    path: Optional[Path]
    hint: str
    detail: str


_CACHE: Dict[str, object] = {}


# ============================================================
# CHECKPOINT DISCOVERY
# Supports both direct Path and legacy dictionary configs.
# ============================================================

def _checkpoint_info(key: str):
    if key not in config.CHECKPOINTS:
        raise ModelUnavailable(f"Unknown checkpoint key: {key}")

    spec = config.CHECKPOINTS[key]

    # New config format: CHECKPOINTS[key] = Path(...)
    if isinstance(spec, (str, Path)):
        path = Path(spec)
        return {
            "path": path,
            "label": key.replace("_", " ").upper(),
            "hint": str(path),
            "folder": path.parent,
        }

    # Legacy config format
    folder = Path(spec["folder"])
    return {
        "path": None,
        "label": spec.get("label", key),
        "hint": spec.get("hint", str(folder)),
        "folder": folder,
        "preferred": spec.get("preferred", []),
        "patterns": spec.get("patterns", []),
        "exclude": spec.get("exclude", []),
    }


def find_checkpoint(key: str) -> Optional[Path]:
    info = _checkpoint_info(key)

    # Direct checkpoint path
    if info["path"] is not None:
        path = info["path"]
        return path if path.is_file() else None

    folder = info["folder"]

    for name in info.get("preferred", []):
        path = folder / name
        if path.is_file():
            return path

    for pattern in info.get("patterns", []):
        for path in sorted(folder.glob(pattern)):
            if any(
                item.lower() in path.name.lower()
                for item in info.get("exclude", [])
            ):
                continue

            if path.is_file():
                return path

    return None


def _require_checkpoint(key: str) -> Path:
    path = find_checkpoint(key)

    if path is None:
        info = _checkpoint_info(key)

        raise ModelUnavailable(
            f"{info['label']} checkpoint not found.\n"
            f"Expected location: {info['hint']}"
        )

    return path


def get_status() -> List[ModelStatus]:
    results = []

    for key in config.CHECKPOINTS:
        info = _checkpoint_info(key)
        path = find_checkpoint(key)

        if path is None:
            detail = "Checkpoint missing"
        elif key in _CACHE:
            detail = f"Loaded: {path.name}"
        else:
            detail = f"Found: {path.name}"

        results.append(
            ModelStatus(
                key=key,
                label=info["label"],
                available=path is not None,
                path=path,
                hint=info["hint"],
                detail=detail,
            )
        )

    return results


# ============================================================
# PYTORCH HELPERS
# ============================================================

def _import_torch():
    try:
        import torch
        return torch
    except Exception as exc:
        raise ModelUnavailable(
            "PyTorch is unavailable.\n"
            "Install PyTorch using the official instructions.\n"
            f"Details: {exc}"
        ) from exc


def get_device():
    torch = _import_torch()
    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


def device_description():
    try:
        torch = _import_torch()

        if torch.cuda.is_available():
            return f"GPU - {torch.cuda.get_device_name(0)}"

        return "CPU"

    except ModelUnavailable:
        return "PyTorch unavailable"


# ============================================================
# CHECKPOINT STATE DICTIONARY
# ============================================================

def _extract_state_dict(torch, checkpoint):
    if isinstance(checkpoint, torch.nn.Module):
        return checkpoint.state_dict()

    if isinstance(checkpoint, dict):
        for key in (
            "model_state_dict",
            "state_dict",
            "model_state",
            "model",
            "net",
        ):
            if key not in checkpoint:
                continue

            value = checkpoint[key]

            if isinstance(value, torch.nn.Module):
                return value.state_dict()

            if isinstance(value, dict):
                return value

        if checkpoint and all(
            hasattr(value, "shape")
            for value in checkpoint.values()
        ):
            return checkpoint

    raise ModelUnavailable(
        "Unrecognized checkpoint format."
    )


def _strip_module_prefix(state_dict):
    return {
        key[7:] if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }


# ============================================================
# STAGE 1 AND STAGE 2: YOLO
# ============================================================

def load_yolo(key: str, expected_task: str):
    if key in _CACHE:
        return _CACHE[key]

    path = _require_checkpoint(key)

    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise ModelUnavailable(
            "Ultralytics is unavailable.\n"
            "Install using: pip install ultralytics\n"
            f"Details: {exc}"
        ) from exc

    try:
        model = YOLO(str(path))
    except Exception as exc:
        raise ModelUnavailable(
            f"Could not load YOLO checkpoint: {path.name}\n"
            f"Details: {exc}"
        ) from exc

    actual_task = getattr(model, "task", None)

    if actual_task and actual_task != expected_task:
        raise ModelUnavailable(
            "Incorrect YOLO task.\n"
            f"Expected: {expected_task}\n"
            f"Found: {actual_task}"
        )

    _CACHE[key] = model
    return model


# ============================================================
# STAGE 3: U-NET
# ============================================================

def load_unet():
    if "unet" in _CACHE:
        return _CACHE["unet"]

    path = _require_checkpoint("unet")
    torch = _import_torch()

    try:
        from core.segmentation import build_unet
    except Exception as exc:
        raise ModelUnavailable(
            "Could not import build_unet from core.segmentation.\n"
            f"Details: {exc}"
        ) from exc

    try:
        checkpoint = torch.load(
            str(path),
            map_location="cpu",
            weights_only=False,
        )
    except Exception as exc:
        raise ModelUnavailable(
            f"Could not read U-Net checkpoint: {path.name}\n"
            f"Details: {exc}"
        ) from exc

    state_dict = _strip_module_prefix(
        _extract_state_dict(torch, checkpoint)
    )

    try:
        model = build_unet()
    except Exception as exc:
        raise ModelUnavailable(
            "Could not build U-Net architecture.\n"
            f"Details: {exc}"
        ) from exc

    try:
        model.load_state_dict(state_dict, strict=True)

    except RuntimeError as exc:
        expected = model.state_dict()

        missing = sorted(
            set(expected) - set(state_dict)
        )

        unexpected = sorted(
            set(state_dict) - set(expected)
        )

        shape_errors = []

        for key in set(expected).intersection(state_dict):
            if tuple(expected[key].shape) != tuple(
                state_dict[key].shape
            ):
                shape_errors.append(
                    f"{key}: expected {tuple(expected[key].shape)}, "
                    f"got {tuple(state_dict[key].shape)}"
                )

        raise ModelUnavailable(
            f"U-Net checkpoint mismatch: {path.name}\n"
            f"Missing keys: {missing[:6]}\n"
            f"Unexpected keys: {unexpected[:6]}\n"
            f"Shape errors: {shape_errors[:6]}"
        ) from exc

    actual_params = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    expected_params = getattr(
        config,
        "UNET_EXPECTED_PARAMS",
        7_765_985,
    )

    if actual_params != expected_params:
        raise ModelUnavailable(
            "U-Net parameter count mismatch.\n"
            f"Actual: {actual_params:,}\n"
            f"Expected: {expected_params:,}"
        )

    model = model.to(get_device())
    model.eval()

    result = {
        "model": model,
        "notes": [],
    }

    _CACHE["unet"] = result
    return result


# ============================================================
# CACHE MANAGEMENT
# ============================================================

def clear_model_cache():
    """Clear loaded models from memory."""
    _CACHE.clear()