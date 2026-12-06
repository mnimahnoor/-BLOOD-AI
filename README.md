# BLOOD-AI: Intelligent Blood Cell Analysis & Research Platform

Classification, object detection and semantic segmentation of blood cells in one Gradio application.

> **Academic research prototype. Not a medical diagnostic system.**

| Page | What it does |
|---|---|
| 01 Dashboard | Overview, model availability (per checkpoint), GPU/CPU, workflow |
| 02 WBC Classification | Upload image, run YOLOv8n-cls and/or MobileNetV2, top-5 probabilities, comparison |
| 03 Blood Cell Detection | YOLOv8 WBC/RBC/Platelets: boxes, confidence, counts, CSV + image download |
| 04 RBC Segmentation | U-Net mask, green overlay, side-by-side, optional metrics vs your ground truth, downloads |
| 05 Model Performance | Recorded metrics (validation and final evaluation kept separate), loss curves if you provide history |
| 06 Dataset & Methodology | Splits, preprocessing per model |
| 07 Research Results | Findings, limitations, open items |
| 08 About Project | Description and disclaimer |

Recorded research metrics (from `config.py`) and live predictions (from your checkpoints) are never mixed.

---

## 1. Project structure

```
BLOOD_AI/
├── app.py                 <- run this
├── config.py              <- paths, preprocessing settings, recorded results
├── requirements.txt
├── README.md
├── models/
│   ├── stage1/            <- yolov8n_cls.pt  and  mobilenetv2.pth
│   ├── stage2/            <- best.pt (YOLOv8 detection)
│   └── stage3/            <- BLOOD_AI_Stage3_Best_UNet.pth
├── core/                  <- inference code
├── utils/visualization.py <- charts and HTML helpers
├── assets/                <- optional confusion-matrix images
└── outputs/               <- downloads created by the app
```

## 2. Where each checkpoint goes

| Stage | File | Location |
|---|---|---|
| 1 | YOLOv8n-cls checkpoint | `models/stage1/yolov8n_cls.pt` (any `.pt` in that folder also works) |
| 1 | MobileNetV2 checkpoint | `models/stage1/mobilenetv2.pth` (any `.pth` in that folder also works) |
| 2 | YOLOv8 detection checkpoint | `models/stage2/best.pt` (any `.pt` in that folder also works) |
| 3 | U-Net checkpoint | `models/stage3/BLOOD_AI_Stage3_Best_UNet.pth` |

A missing checkpoint only disables its own stage. The app shows exactly where to put the file.

### MobileNetV2: information the app will NOT guess
1. **Class names / index order.** The number of classes is read from the checkpoint, but names are not
   guessed. Provide them either in `models/stage1/mobilenetv2_classes.json`, for example
   `["EOSINOPHIL", "LYMPHOCYTE", "MONOCYTE", "NEUTROPHIL"]` (in the SAME order as your training class indices),
   or in `MOBILENET_CLASS_NAMES` in `config.py`. Otherwise results show `class_0, class_1, ...` with a warning.
2. **Preprocessing.** `config.py` uses 224x224, ImageNet mean/std. Check your Stage 1 notebook and edit
   `MOBILENET_INPUT_SIZE`, `MOBILENET_MEAN`, `MOBILENET_STD` if training used different values.
3. **Architecture.** The loader expects torchvision `mobilenet_v2` with a single Linear classifier head.

### U-Net
The architecture (encoder 32-64-128-256, bottleneck 512, transposed convolutions, 7,765,985 parameters) is in
`core/segmentation.py`. If the layer names in your checkpoint differ but the layer order and shapes are identical,
the loader matches by order and says so on the page. If the shapes differ, it refuses and shows example keys; in
that case paste the `UNet` class from your Stage 3 notebook into `build_unet()`.
Optional: put `training_history.csv` (columns `epoch,train_loss,val_loss`) in `models/stage3/` to show real loss curves.

---

## 3. Windows 11 + VS Code setup

1. Install **Python 3.10, 3.11 or 3.12** from python.org. Tick **"Add python.exe to PATH"**.
2. Install **Visual Studio Code** and the **Python** extension.
3. Copy the `BLOOD_AI` folder to your computer, then in VS Code: **File > Open Folder** and choose it.
4. Open a terminal: **Terminal > New Terminal**.
5. Create and activate a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate
   ```
   If PowerShell says scripts are disabled, run once:
   `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` (or use the **Command Prompt** terminal).
6. (Optional, NVIDIA GPU only) install the CUDA build of PyTorch first, using the command from pytorch.org.
   Without this, the CPU build is installed, which works fine for this app.
7. Install the packages:
   ```
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
8. Copy your checkpoints into the `models/` folders (section 2).
9. Launch:
   ```
   python app.py
   ```
   The browser opens at `http://127.0.0.1:7860`. Stop the app with `Ctrl + C`.

## 4. Using the app
- **Classification:** upload an image, choose a model (or *Compare both*), press *Classify*.
- **Detection:** upload an image and set confidence / IoU / image size. Use the same values as your evaluation when
  comparing with recorded results. The *Excluding edge-touching* column helps check the border-cell effect.
- **Segmentation:** upload an image, adjust the threshold, optionally upload a ground-truth mask to get Dice/IoU for
  that image. Metrics are computed at 256x256, the resolution of the original test evaluation.
- Downloads appear under each result and are also saved in `outputs/`.

## 5. Troubleshooting

| Problem | Fix |
|---|---|
| `python` is not recognised | Reinstall Python with "Add to PATH", or use `py -3.11` instead of `python`. |
| `venv\Scripts\activate` blocked | Use `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or the Command Prompt terminal. |
| `No module named ...` | The virtual environment is not active, or run `pip install -r requirements.txt` again. |
| PyTorch install fails | Use Python 3.10-3.12 (very new Python versions may lack wheels). |
| Stage shows "checkpoint not found" | Put the file in the folder from section 2, press *Refresh model status*. |
| "is a 'detect' model, but ... 'classify'" | A checkpoint is in the wrong `models/` sub-folder. |
| U-Net "does not match the architecture" | Paste your own `UNet` class into `build_unet()` (section 2). |
| MobileNetV2 shows `class_0, class_1` | Add `mobilenetv2_classes.json` (section 2). |
| Port 7860 in use | Close the other instance; Gradio will otherwise pick the next free port (see the terminal). |
| Very slow predictions | Normal on CPU for large images; reduce the detection image size. |
| Pages look light instead of dark | Hard refresh the browser (`Ctrl + F5`). |

## 6. Known research caveats (also shown in the app)
- The U-Net does **semantic** segmentation: touching RBCs merge. Region counts are not cell counts.
- Stage 2 recorded validation metrics and the final evaluation are separate records.
- The recorded test confusion matrix and counting report disagree; a single consistent evaluation of `best.pt` on
  the 126 test images is still pending.
- Two different sets of Stage 2 validation numbers exist in your notes; confirm which belongs to the final model.
