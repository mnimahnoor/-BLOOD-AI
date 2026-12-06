"""
core/segmentation.py - Stage 3: custom U-Net for RBC semantic segmentation.

Architecture (from the project description; verified to give exactly 7,765,985 parameters):
    encoder channels 32-64-128-256, bottleneck 512, transposed-conv decoder,
    DoubleConv = (Conv3x3 + BatchNorm + ReLU) x 2, final 1x1 conv with 1 output channel (logits).

Training preprocessing reproduced at inference:
    RGB -> resize 256x256 -> divide by 255 -> NO mean/std -> sigmoid(logits) > threshold.

LIMITATION: this is SEMANTIC segmentation. Touching RBCs merge into one region, so the number of
connected regions is NOT a reliable RBC count.
"""
from dataclasses import dataclass
from typing import Dict, Optional

import cv2
import numpy as np

import config
from core import image_processing as ip
from core import model_loader as ml

_UNET_CLASS = None


def build_unet():
    """Create an (untrained) U-Net instance. torch is imported lazily."""
    global _UNET_CLASS
    if _UNET_CLASS is None:
        import torch
        import torch.nn as nn

        class DoubleConv(nn.Module):
            def __init__(self, in_ch, out_ch):
                super().__init__()
                self.block = nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
                    nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
                )

            def forward(self, x):
                return self.block(x)

        class UNet(nn.Module):
            def __init__(self, in_channels=3, out_channels=1,
                         channels=config.UNET_ENCODER_CHANNELS, bottleneck=config.UNET_BOTTLENECK_CHANNELS):
                super().__init__()
                # Layer names MUST match the training notebook (enc1..enc4, up4..up1, dec4..dec1,
                # output), otherwise load_state_dict() fails with "Missing/Unexpected key(s)".
                c1, c2, c3, c4 = channels
                self.pool = nn.MaxPool2d(2)

                self.enc1 = DoubleConv(in_channels, c1)
                self.enc2 = DoubleConv(c1, c2)
                self.enc3 = DoubleConv(c2, c3)
                self.enc4 = DoubleConv(c3, c4)

                self.bottleneck = DoubleConv(c4, bottleneck)

                self.up4 = nn.ConvTranspose2d(bottleneck, c4, 2, 2)
                self.dec4 = DoubleConv(c4 * 2, c4)
                self.up3 = nn.ConvTranspose2d(c4, c3, 2, 2)
                self.dec3 = DoubleConv(c3 * 2, c3)
                self.up2 = nn.ConvTranspose2d(c3, c2, 2, 2)
                self.dec2 = DoubleConv(c2 * 2, c2)
                self.up1 = nn.ConvTranspose2d(c2, c1, 2, 2)
                self.dec1 = DoubleConv(c1 * 2, c1)

                self.output = nn.Conv2d(c1, out_channels, 1)

            def forward(self, x):
                e1 = self.enc1(x)
                e2 = self.enc2(self.pool(e1))
                e3 = self.enc3(self.pool(e2))
                e4 = self.enc4(self.pool(e3))

                b = self.bottleneck(self.pool(e4))

                d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
                d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
                d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
                d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

                return self.output(d1)

        _UNET_CLASS = UNet
    return _UNET_CLASS()


# ----------------------------------------------------------------------------
# Metrics (pure numpy, computed at 256x256 like the original test evaluation)
# ----------------------------------------------------------------------------
def compute_metrics(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    p, g = pred.astype(bool), gt.astype(bool)
    tp = float(np.logical_and(p, g).sum())
    fp = float(np.logical_and(p, ~g).sum())
    fn = float(np.logical_and(~p, g).sum())
    tn = float(np.logical_and(~p, ~g).sum())
    eps = 1e-8
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    return {
        "Dice": 2 * tp / (2 * tp + fp + fn + eps),
        "IoU": tp / (tp + fp + fn + eps),
        "Precision": precision,
        "Recall": recall,
        "F1": 2 * precision * recall / (precision + recall + eps),
        "Pixel accuracy": (tp + tn) / (tp + tn + fp + fn + eps),
    }


@dataclass
class SegmentationResult:
    original: np.ndarray
    mask: np.ndarray            # uint8, 0 / 255, same size as the original
    overlay: np.ndarray
    comparison: np.ndarray
    coverage_pct: float
    n_regions: int
    metrics: Optional[Dict[str, float]]
    notes: list


def segment(img_rgb: np.ndarray, threshold: float = config.UNET_DEFAULT_THRESHOLD,
            gt_gray: Optional[np.ndarray] = None, show_contours: bool = False,
            min_region_area: int = 50) -> SegmentationResult:
    bundle = ml.load_unet()               # checks checkpoint + torch first (clear messages)
    import torch
    model = bundle["model"]
    size = config.UNET_INPUT_SIZE
    h, w = img_rgb.shape[:2]

    # --- training preprocessing: resize -> [0,1] -> tensor (no mean/std) ---
    small = ip.resize_image(img_rgb, size, cv2.INTER_LINEAR)
    x = torch.from_numpy(small.astype(np.float32).transpose(2, 0, 1) / 255.0).unsqueeze(0).to(ml.get_device())
    with torch.no_grad():
        prob = torch.sigmoid(model(x))[0, 0].cpu().numpy()          # 256 x 256 probabilities

    # --- metrics at 256x256 (same resolution the model was evaluated at) ---
    metrics = None
    if gt_gray is not None:
        gt_small = cv2.resize(gt_gray, (size, size), interpolation=cv2.INTER_NEAREST)
        metrics = compute_metrics(prob > threshold, (gt_small.astype(np.float32) / 255.0) > 0.5)

    # --- display: upsample probabilities to the original size, then threshold ---
    prob_full = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
    mask = ((prob_full > threshold).astype(np.uint8)) * 255

    overlay = ip.make_overlay(img_rgb, mask)
    if show_contours:
        overlay = ip.draw_contours(overlay, mask)

    n_labels, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    n_regions = int(sum(1 for i in range(1, n_labels) if stats[i, cv2.CC_STAT_AREA] >= min_region_area))
    comparison = ip.side_by_side([img_rgb, mask, overlay], ["Original", "Predicted mask", "Green overlay"])
    return SegmentationResult(img_rgb, mask, overlay, comparison, float((mask > 0).mean() * 100),
                              n_regions, metrics, list(bundle["notes"]))
