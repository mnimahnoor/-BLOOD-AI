
from pathlib import Path

# ==========================================
# BLOOD-AI PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODELS_DIR = BASE_DIR / "models"
STAGE1_DIR = MODELS_DIR / "stage1"
STAGE2_DIR = MODELS_DIR / "stage2"
STAGE3_DIR = MODELS_DIR / "stage3"

OUTPUT_DIR = BASE_DIR / "outputs"
ASSETS_DIR = BASE_DIR / "assets"

for directory in [
    MODELS_DIR, STAGE1_DIR, STAGE2_DIR,
    STAGE3_DIR, OUTPUT_DIR, ASSETS_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)


# ==========================================
# MODEL CHECKPOINTS
# ==========================================

CHECKPOINTS = {
    "yolo_cls": STAGE1_DIR / "best.pt",
    "yolo_det": STAGE2_DIR / "best.pt",
    "unet": STAGE3_DIR / "Copy of BLOOD_AI_Stage3_Best_UNet.pth",
}


# ==========================================
# STAGE 1: CLASSIFICATION
# ==========================================

STAGE1_INPUT_SIZE = 224

STAGE1_CLASS_NAMES = [
    "Eosinophil",
    "Lymphocyte",
    "Monocyte",
    "Neutrophil",
]

STAGE1_TOP_K = 4

STAGE1_RESULTS = {
    "YOLOv8n-cls": {
        "Top-1 accuracy": 84.12,
        "Top-5 accuracy": 100.00,
    },
    "MobileNetV2": {
        "Test accuracy": 53.00,
        "Macro precision": 63.54,
        "Macro recall": 52.99,
        "Macro F1": 49.28,
        "historical_only": True,
    },
}

# Historical preprocessing size has not been verified.
MOBILENET_INPUT_SIZE = "Not verified"


# ==========================================
# STAGE 2: OBJECT DETECTION
# ==========================================

STAGE2_INPUT_SIZE = 640

STAGE2_CLASS_NAMES = [
    "WBC",
    "RBC",
    "Platelets",
]

STAGE2_CONFIDENCE = 0.25
STAGE2_IOU = 0.45

STAGE2_VALIDATION = {
    "Precision": 97.06,
    "Recall": 95.16,
    "mAP50": 98.58,
    "mAP50-95": 86.74,
}

# Separate final evaluation record
STAGE2_FINAL_EVAL = {
    "TP": 1846,
    "FP": 561,
    "FN": 22,
    "Micro precision": 76.69,
    "Micro recall": 98.82,
    "Micro F1": 86.36,
}

# Audit values have not yet been recovered.
STAGE2_AUDIT_VALIDATION = {
    "Precision": "Not available",
    "Recall": "Not available",
    "mAP50": "Not available",
    "mAP50-95": "Not available",
}

# Original per-class counting report is incomplete.
# Do not substitute invented predictions.
STAGE2_TEST_COUNTING = {
    "Class": [],
    "Actual": [],
    "Predicted": [],
}

# Confirmed dataset split information
STAGE2_DATASET = [
    {"Split": "Train", "Images": 881, "Objects": 12495},
    {"Split": "Validation", "Images": 252, "Objects": 3752},
    {"Split": "Test", "Images": 126, "Objects": 1881},
]


# ==========================================
# STAGE 3: U-NET SEGMENTATION
# ==========================================

UNET_INPUT_SIZE = 256

UNET_ENCODER_CHANNELS = (32, 64, 128, 256)
UNET_BOTTLENECK_CHANNELS = 512

UNET_EXPECTED_PARAMS = 7_765_985
UNET_DEFAULT_THRESHOLD = 0.5

STAGE3_TEST = {
    "Dice": 0.9611,
    "IoU": 0.9251,
    "Precision": 0.9591,
    "Recall": 0.9631,
    "F1": 0.9611,
    "Pixel accuracy": 0.9772,
}

STAGE3_DATASET = [
    {"Split": "Train", "Matched pairs": 118},
    {"Split": "Validation", "Matched pairs": 25},
    {"Split": "Test", "Matched pairs": 26},
]

STAGE3_TRAINING = {
    "Architecture": "U-Net",
    "Encoder channels": "32-64-128-256",
    "Bottleneck channels": 512,
    "Input size": "256 x 256 RGB",
    "Optimizer": "Adam",
    "Learning rate": 0.001,
    "Batch size": 8,
    "Maximum epochs": 30,
    "Loss": "0.5 BCEWithLogits + 0.5 Soft Dice",
    "Seed": 42,
    "Device": "Tesla T4",
    "Best validation loss": 0.0636,
    "Best epoch": 29,
    "Parameters": 7765985,
}

UNET_TRAINING_HISTORY_CSV = STAGE3_DIR / "training_history.csv"


# ==========================================
# ASSETS
# ==========================================

ASSET_FILES = {
    "stage2_confusion_matrix": ASSETS_DIR / "stage2_confusion_matrix.png",
    "stage2_confusion_matrix_normalized": ASSETS_DIR / "stage2_confusion_matrix_normalized.png",
}


# ==========================================
# APPLICATION SETTINGS
# ==========================================

APP_TITLE = "BLOOD CELL-AI"

APP_DESCRIPTION = (
    "Multi-stage blood cell analysis using "
    "YOLOv8 classification, YOLOv8 detection, "
    "and U-Net segmentation."
)

APP_THEME = "dark"

DISCLAIMER = (
    "Academic research prototype only. "
    "Not a medical device and not intended "
    "for diagnosis or treatment decisions."
)
