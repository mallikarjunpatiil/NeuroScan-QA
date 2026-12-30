"""NeuroScan QA pipeline package.

Aligned with IEC 62304 modular software architecture for research-grade
brain MRI quality control, preprocessing, ONNX segmentation, and reporting.
"""

from pipeline.constants import (
    AI_SUGGESTION_LABEL,
    APP_NAME,
    APP_VERSION,
    CROP_SHAPE,
    DUMMY_LABEL,
    MODALITIES,
    MODEL_VERSION,
    ONNX_CHANNEL_MAP,
    PERSISTENT_DISCLAIMER,
    REGION_COLORS_RGB,
    REGION_ORDER,
    REPORT_DISCLAIMER,
    UNRELIABLE_REMINDER,
)

__all__ = [
    "AI_SUGGESTION_LABEL",
    "APP_NAME",
    "APP_VERSION",
    "CROP_SHAPE",
    "DUMMY_LABEL",
    "MODALITIES",
    "MODEL_VERSION",
    "ONNX_CHANNEL_MAP",
    "PERSISTENT_DISCLAIMER",
    "REGION_COLORS_RGB",
    "REGION_ORDER",
    "REPORT_DISCLAIMER",
    "UNRELIABLE_REMINDER",
]
