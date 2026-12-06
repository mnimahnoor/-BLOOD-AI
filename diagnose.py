"""
diagnose.py - finds out WHY the BLOOD-AI app says "models could not be loaded".

Put this file in the project root (next to app.py and config.py) and run:
    python diagnose.py
Then send me the whole output (copy-paste or screenshot).
"""
import importlib
import os
import sys
import traceback

import numpy as np

print("=" * 70)
print("Python  :", sys.version.split()[0], "|", sys.executable)
print("Folder  :", os.getcwd())
print("=" * 70)

print("\n[1] Packages used by the app (must be installed in THIS Python)")
for mod in ("torch", "torchvision", "ultralytics", "cv2", "gradio", "numpy", "PIL", "pandas"):
    try:
        m = importlib.import_module(mod)
        print(f"  [OK]   {mod:12s} {getattr(m, '__version__', '')}")
    except Exception as e:
        print(f"  [FAIL] {mod:12s} {type(e).__name__}: {e}")

print("\n[2] Model files on disk")
try:
    import config
    for key, c in config.CHECKPOINTS.items():
        folder = c["folder"]
        files = sorted(os.listdir(folder)) if os.path.isdir(folder) else None
        print(f"  {c['label']}  ->  {folder}")
        if files is None:
            print("      FOLDER DOES NOT EXIST")
        elif not files:
            print("      (empty)")
        else:
            for f in files:
                p = os.path.join(folder, f)
                size = os.path.getsize(p) / 1e6 if os.path.isfile(p) else 0
                print(f"      {f}  ({size:.1f} MB)")
except Exception:
    print("  Could not read config.py:")
    traceback.print_exc()

print("\n[3] What the app's model loader reports")
try:
    from core import model_loader as ml
    for s in ml.get_status():
        print(f"  [{'OK' if s.available else 'MISSING'}] {s.label}: {s.detail}")
except Exception:
    print("  model_loader failed to import / run:")
    traceback.print_exc()

# A synthetic 'blood smear' like image. We only need the models to LOAD and RUN, not to find cells.
rng = np.random.RandomState(0)
img = (rng.rand(480, 640, 3) * 60 + 150).astype("uint8")

print("\n[4] Stage 2 detection: load + run on a dummy image")
try:
    from core import detection
    res = detection.detect(img, 0.25, 0.7, 640, 2, True)
    print("  OK. The detection model loaded and ran. Counts on dummy image:")
    print(res.counts.to_string(index=False))
except Exception:
    print("  FAILED with this error (send me this):")
    traceback.print_exc()

print("\n[5] Stage 3 segmentation: load + run on a dummy image")
try:
    from core import segmentation
    res = segmentation.segment(img, 0.5, None, False, 50)
    print(f"  OK. The U-Net loaded and ran. Predicted cell area on dummy image: {res.coverage_pct:.1f}%")
except Exception:
    print("  FAILED with this error (send me this):")
    traceback.print_exc()

print("\nDone. Send me everything printed above.")
