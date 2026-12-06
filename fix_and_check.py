"""
fix_and_check.py  -  run from the PROJECT folder (the one that contains app.py and core/):

    python fix_and_check.py

1. Fixes the wrong import  `from BLOOD_AI.core...`  ->  `from core...`  in app.py, core/ and utils/
   (a backup copy  <file>.bak  is saved first).
2. Checks that core/segmentation.py is the fixed U-Net (layer name 'output', not 'out_conv').
3. Opens every .pt file in models/ and prints what kind of model it really is (detect / classify)
   so you can see which file belongs to which stage.
"""
import os
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
print("Project folder:", ROOT)
if not (ROOT / "core").is_dir():
    print("ERROR: no 'core' folder here. Put this file next to app.py and run it again.")
    sys.exit(1)

# ---------------------------------------------------------------- 1. import fix
PATTERN = re.compile(r"^(\s*)from\s+BLOOD_AI\.(core|utils)(\S*)\s+import\s", re.M)


def fix_text(text):
    return PATTERN.sub(lambda m: f"{m.group(1)}from {m.group(2)}{m.group(3)} import ", text)


print("\n[1] Import fix")
targets = [ROOT / "app.py"] + sorted((ROOT / "core").glob("*.py")) + sorted((ROOT / "utils").glob("*.py"))
changed = 0
for p in targets:
    if not p.is_file():
        continue
    old = p.read_text(encoding="utf-8")
    new = fix_text(old)
    if new != old:
        shutil.copy(p, str(p) + ".bak")
        p.write_text(new, encoding="utf-8")
        n = len(PATTERN.findall(old))
        print(f"  fixed {n} line(s) in {p.relative_to(ROOT)}  (backup: {p.name}.bak)")
        changed += 1
if not changed:
    print("  nothing to fix.")
left = []
for p in targets:
    if p.is_file():
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if "BLOOD_AI." in line and ("import" in line) and not line.strip().startswith("#"):
                left.append(f"{p.relative_to(ROOT)}:{i}: {line.strip()}")
if left:
    print("  Lines that still mention BLOOD_AI (send these to me):")
    for l in left:
        print("   ", l)

# ---------------------------------------------------------------- 2. segmentation.py version
print("\n[2] core/segmentation.py version")
seg = ROOT / "core" / "segmentation.py"
if seg.is_file():
    s = seg.read_text(encoding="utf-8")
    if "out_conv" in s:
        print("  OLD version (has 'out_conv'). Replace it with the fixed segmentation.py I sent.")
    elif "self.output" in s:
        print("  OK: fixed version ('output' layer).")
    else:
        print("  Could not tell which version this is.")
else:
    print("  core/segmentation.py not found!")

# ---------------------------------------------------------------- 3. what is each .pt?
print("\n[3] What each .pt file really is")
try:
    from ultralytics import YOLO
except Exception as e:
    print("  ultralytics not importable:", e)
    sys.exit(0)

for stage in ("stage1", "stage2", "stage3"):
    folder = ROOT / "models" / stage
    for f in sorted(folder.glob("*.pt")):
        try:
            m = YOLO(str(f))
            names = m.names if isinstance(m.names, dict) else dict(enumerate(m.names))
            short = list(names.values())
            print(f"  models/{stage}/{f.name:22s} task = {m.task:9s} classes = {short[:6]}{' ...' if len(short) > 6 else ''}")
        except Exception as e:
            print(f"  models/{stage}/{f.name:22s} could not be opened: {type(e).__name__}: {e}")

print("\nWhat you need:")
print("  models/stage1  ->  a file whose task is 'classify'")
print("  models/stage2  ->  a file whose task is 'detect' and classes WBC, RBC, Platelets")
print("Send me this whole output.")
