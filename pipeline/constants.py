"""Shared constants and regulatory safety labels for NeuroScan QA."""

from __future__ import annotations

APP_NAME = "NeuroScan QA"
APP_VERSION = "0.1.0-research"
MODEL_VERSION = "SegResNet-BraTS2020-FP16-v1.0"
DEFAULT_MODEL_PATH = "models/model_fp16.onnx"

PERSISTENT_DISCLAIMER = (
    "Research prototype. Not a medical device. Not for clinical use."
)
REPORT_DISCLAIMER = "Research prototype, not a medical device"
AI_SUGGESTION_LABEL = "AI suggestion, pending clinician review"
UNRELIABLE_REMINDER = "This result should not be relied on."
DUMMY_LABEL = "DUMMY, FOR TESTING ONLY"

MODALITIES: tuple[str, ...] = ("T1", "T1ce", "T2", "FLAIR")
REGION_ORDER: tuple[str, ...] = ("WT", "TC", "ET")
REGION_NAMES: dict[str, str] = {
    "WT": "Whole Tumor (WT)",
    "TC": "Tumor Core (TC)",
    "ET": "Enhancing Tumor (ET)",
}

# ONNX output (1, 3, 128, 128, 128): channel 0 = TC, 1 = WT, 2 = ET
ONNX_CHANNEL_MAP: dict[str, int] = {
    "TC": 0,
    "WT": 1,
    "ET": 2,
}

# BraTS integer label convention for exported mask (.nii.gz)
BRATS_EXPORT_LABELS: dict[str, int] = {
    "NCR_NET": 1,  # TC minus ET
    "ED": 2,       # WT minus TC
    "ET": 4,       # Enhancing Tumor
}

# Display overlay colors (RGB 0..255)
REGION_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "WT": (250, 204, 21),   # Yellow
    "TC": (220, 38, 38),    # Red
    "ET": (37, 99, 235),    # Blue
}

REGION_COLORS_HEX: dict[str, str] = {
    "WT": "#FACC15",
    "TC": "#DC2626",
    "ET": "#2563EB",
}

CROP_SHAPE: tuple[int, int, int] = (128, 128, 128)
DEFAULT_THRESHOLD: float = 0.5
DEFAULT_MIN_COMPONENT_VOXELS: int = 50
