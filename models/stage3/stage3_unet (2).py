"""
BLOOD-AI Stage 3: RBC semantic segmentation (U-Net) loader + predictor.

Matches the actual Stage 3 training notebook (Untitled5.ipynb):
  - UNet 32-64-128-256, bottleneck 512, DoubleConv with `.block`, conv bias=True,
    final layer named `output` (7,765,985 parameters)
  - checkpoint = raw model.state_dict() (a wrapped {"model_state_dict": ...} is also accepted)
  - preprocessing: RGB, resize 256x256 (PIL default = bicubic), divide by 255 (no mean/std)
  - output: sigmoid, threshold 0.5

Usage:
    from stage3_unet import load_stage3, predict_mask, overlay_mask
    model = load_stage3("models/stage3/BLOOD_AI_Stage3_Best_UNet.pth")
    mask  = predict_mask(model, Image.open("smear.png"))   # PIL 'L' image, 0/255
    over  = overlay_mask(Image.open("smear.png"), mask)

Command line test:
    python stage3_unet.py models/stage3/BLOOD_AI_Stage3_Best_UNet.pth smear.png
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, base=32):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.enc1 = DoubleConv(in_channels, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.enc4 = DoubleConv(base * 4, base * 8)
        self.bottleneck = DoubleConv(base * 8, base * 16)
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, 2)
        self.dec4 = DoubleConv(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, 2)
        self.dec3 = DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.dec2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.dec1 = DoubleConv(base * 2, base)
        self.output = nn.Conv2d(base, out_channels, 1)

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


def _torch_load(path, device):
    # weights_only=False because the checkpoint is a dict with plain Python values
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # older torch without the weights_only argument
        return torch.load(path, map_location=device)


def load_stage3(path, device="cpu"):
    """Load the Stage 3 U-Net. Returns (model) in eval mode; image size is on model.img_size."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Stage 3 model not found: {path}")

    ckpt = _torch_load(path, device)
    img_size = 256
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
        img_size = int(ckpt.get("img_size", 256))
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    elif isinstance(ckpt, dict):
        state = ckpt
    else:
        raise TypeError(
            "This file holds a full pickled model, not a state_dict. "
            "Re-save it with torch.save(model.state_dict(), ...)."
        )

    state = {k.replace("module.", "", 1): v for k, v in state.items()}

    if "enc1.block.0.weight" not in state:
        raise KeyError(
            "Checkpoint keys do not match the Stage 3 U-Net (expected 'enc1.block.0.weight'). "
            f"First keys found: {list(state.keys())[:5]}"
        )

    base = state["enc1.block.0.weight"].shape[0]  # detect base channels (32/64/...)
    model = UNet(3, 1, base).to(device)
    model.load_state_dict(state)
    model.eval()
    model.img_size = img_size
    model.device_name = device
    return model


@torch.no_grad()
def predict_prob(model, pil_img, device="cpu"):
    size = getattr(model, "img_size", 256)
    w, h = pil_img.size
    x = np.asarray(
        pil_img.convert("RGB").resize((size, size), Image.Resampling.BICUBIC),
        dtype=np.float32,
    ) / 255.0
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(device)
    prob = torch.sigmoid(model(x))[0, 0].cpu().numpy()
    return prob, (w, h)


def predict_mask(model, pil_img, threshold=0.5, device="cpu"):
    """Return binary mask (PIL 'L', 0/255) resized back to the original image size."""
    prob, (w, h) = predict_prob(model, pil_img, device)
    mask = (prob >= threshold).astype(np.uint8) * 255
    return Image.fromarray(mask).resize((w, h), Image.Resampling.NEAREST)


def overlay_mask(pil_img, mask_img, color=(255, 0, 80), alpha=0.35):
    """Blend the mask over the original image for display."""
    base = np.asarray(pil_img.convert("RGB"), dtype=np.float32)
    m = np.asarray(mask_img.resize(pil_img.size, Image.Resampling.NEAREST)) > 0
    col = np.array(color, dtype=np.float32)
    base[m] = base[m] * (1 - alpha) + col * alpha
    return Image.fromarray(base.astype(np.uint8))


def rbc_coverage(mask_img):
    """Fraction of the image covered by RBC foreground (0-1)."""
    return float((np.asarray(mask_img) > 0).mean())


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python stage3_unet.py <model.pth> <image>")
        sys.exit(1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = load_stage3(sys.argv[1], dev)
    img = Image.open(sys.argv[2])
    mk = predict_mask(m, img, device=dev)
    out_mask = Path(sys.argv[2]).with_name(Path(sys.argv[2]).stem + "_stage3_mask.png")
    out_over = Path(sys.argv[2]).with_name(Path(sys.argv[2]).stem + "_stage3_overlay.png")
    mk.save(out_mask)
    overlay_mask(img, mk).save(out_over)
    print(f"OK. base={m.enc1.block[0].out_channels}, img_size={m.img_size}, RBC coverage={rbc_coverage(mk):.1%}")
    print("Saved:", out_mask, out_over)
