"""
core/image_processing.py - Image loading, validation, drawing and saving helpers (OpenCV + Pillow).

Convention used everywhere in this project:
  * images inside the app are RGB uint8 numpy arrays (what Gradio gives us),
  * Ultralytics expects BGR numpy arrays, so we convert right before calling YOLO.
No enhancement (contrast, blur, ...) is applied: only what each model needs.
"""
import time
from typing import List, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

import config


def to_rgb_uint8(image) -> np.ndarray:
    """Validate an uploaded image and return an RGB uint8 array (H, W, 3)."""
    if image is None:
        raise ValueError("No image provided. Please upload an image first.")
    if isinstance(image, Image.Image):
        arr = np.array(image.convert("RGB"))
    else:
        arr = np.asarray(image)

    if arr.ndim == 2:                                   # grayscale -> RGB
        arr = np.stack([arr] * 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 4:           # RGBA -> RGB (alpha dropped)
        arr = arr[..., :3]
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Unsupported image shape {arr.shape}. Upload a normal RGB image.")

    if arr.dtype != np.uint8:
        if arr.dtype.kind == "f" and arr.size and arr.max() <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    h, w = arr.shape[:2]
    if h < 16 or w < 16:
        raise ValueError("Image is too small (minimum 16 x 16 pixels).")
    return np.ascontiguousarray(arr)


def rgb_to_bgr(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def resize_image(img: np.ndarray, size: int, interpolation=cv2.INTER_LINEAR) -> np.ndarray:
    """Resize to (size, size). Use INTER_LINEAR for photos, INTER_NEAREST for masks."""
    return cv2.resize(img, (size, size), interpolation=interpolation)


def draw_boxes(img: np.ndarray, boxes: np.ndarray, labels: Sequence[str],
               colors: Sequence[Tuple[int, int, int]], show_labels: bool = True) -> np.ndarray:
    """Draw bounding boxes (x1, y1, x2, y2) on a copy of an RGB image."""
    out = img.copy()
    h, w = out.shape[:2]
    thickness = max(1, int(round(min(h, w) / 500)))
    font_scale = max(0.35, min(h, w) / 1400)
    for (x1, y1, x2, y2), label, color in zip(boxes, labels, colors):
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(out, p1, p2, color, thickness)
        if show_labels:
            (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            top = max(p1[1] - th - base, 0)
            cv2.rectangle(out, (p1[0], top), (p1[0] + tw + 2, top + th + base), color, -1)
            cv2.putText(out, label, (p1[0] + 1, top + th), cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def make_overlay(img: np.ndarray, mask: np.ndarray, color=(0, 255, 0), alpha: float = 0.45) -> np.ndarray:
    """Blend a coloured (default green) mask over an RGB image."""
    out = img.copy()
    m = mask > 0
    if m.any():
        blended = (1 - alpha) * out[m].astype(np.float32) + alpha * np.array(color, dtype=np.float32)
        out[m] = blended.astype(np.uint8)
    return out


def draw_contours(img: np.ndarray, mask: np.ndarray, color=(255, 215, 0)) -> np.ndarray:
    """Draw outlines of mask regions on a copy of the image."""
    out = img.copy()
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    thickness = max(1, int(round(min(out.shape[:2]) / 400)))
    cv2.drawContours(out, contours, -1, color, thickness)
    return out


def side_by_side(images: List[np.ndarray], titles: List[str]) -> np.ndarray:
    """Concatenate images horizontally (same height) with a title strip on top."""
    target_h = images[0].shape[0]
    panels = []
    for im, title in zip(images, titles):
        if im.ndim == 2:
            im = np.stack([im] * 3, axis=-1)
        scale = target_h / im.shape[0]
        im = cv2.resize(im, (max(1, int(im.shape[1] * scale)), target_h), interpolation=cv2.INTER_NEAREST)
        bar = np.full((34, im.shape[1], 3), (10, 22, 40), dtype=np.uint8)
        cv2.putText(bar, title, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (94, 234, 212), 1, cv2.LINE_AA)
        panels.append(np.vstack([bar, im]))
        panels.append(np.full((panels[-1].shape[0], 6, 3), (10, 22, 40), dtype=np.uint8))
    return np.hstack(panels[:-1])


def save_image(arr: np.ndarray, prefix: str) -> str:
    """Save an RGB (or 2-D mask) array as PNG in outputs/ and return the file path."""
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = config.OUTPUT_DIR / f"{prefix}_{int(time.time() * 1000)}.png"
    Image.fromarray(arr).save(path)
    return str(path)
