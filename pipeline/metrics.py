"""Display-only MRI enhancement and quantitative image-quality metrics.

[REQ-ENH-01] Apply per-slice denoising and CLAHE strictly for visualization.
NEVER feed enhanced images into the segmentation model.
[REQ-MET-01] Compute mean, std, RMS contrast, Shannon entropy, Laplacian
sharpness, Sobel edge strength, and noise estimate for original vs enhanced
slices across modalities.
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from pipeline.constants import REGION_COLORS_RGB, REGION_ORDER


def normalize_slice_to_uint8(slice_2d: np.ndarray) -> np.ndarray:
    """Robustly normalize a 2D float MRI slice to uint8 [0, 255] for display."""
    arr = np.asarray(slice_2d, dtype=np.float32)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    nz = arr[arr > 0]
    if nz.size == 0:
        nz = arr[arr != 0]
    if nz.size == 0:
        return np.zeros(arr.shape, dtype=np.uint8)

    lo = float(np.percentile(nz, 0.5))
    hi = float(np.percentile(nz, 99.5))
    if hi <= lo:
        hi = float(np.max(arr))
        lo = float(np.min(arr))
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)

    scaled = np.clip((arr - lo) / (hi - lo), 0.0, 1.0) * 255.0
    # Keep zero background at 0 when original background was 0
    out = scaled.astype(np.uint8)
    out[arr == 0] = 0
    return out


def enhance_slice_for_display(
    slice_2d: np.ndarray,
    *,
    denoise_h: float = 6.0,
    clahe_clip: float = 2.0,
    clahe_grid: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply Non-Local Means denoising + CLAHE to a 2D slice for DISPLAY ONLY.

    WARNING: Enhanced slices are purely for human visual inspection and are
    NEVER passed to the ONNX segmentation model.
    """
    orig_u8 = normalize_slice_to_uint8(slice_2d)
    if np.max(orig_u8) == 0:
        return orig_u8

    denoised = cv2.fastNlMeansDenoising(
        orig_u8, None, h=denoise_h, templateWindowSize=7, searchWindowSize=21
    )
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=clahe_grid)
    enhanced = clahe.apply(denoised)
    # Keep pure background dark so brain boundary remains crisp
    enhanced[orig_u8 == 0] = 0
    return enhanced


def _immerkaer_noise_estimate(img_u8: np.ndarray) -> float:
    """Estimate 2D additive noise std using Immerkaer's 3x3 operator."""
    arr = img_u8.astype(np.float64)
    kernel = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=np.float64)
    resp = cv2.filter2D(arr, cv2.CV_64F, kernel)
    fg = img_u8 > 0
    vals = np.abs(resp[fg]) if np.any(fg) else np.abs(resp.ravel())
    if vals.size == 0:
        return 0.0
    return float(np.sqrt(np.pi / 2.0) * np.mean(vals) / 6.0)


def compute_slice_quality_metrics(img_u8: np.ndarray) -> dict[str, float]:
    """Compute image quality metrics for a single uint8 2D MRI slice."""
    arr = np.asarray(img_u8, dtype=np.float64)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr))
    rms_contrast = float(np.sqrt(np.mean((arr - mean_val) ** 2)))

    hist, _ = np.histogram(img_u8.ravel(), bins=256, range=(0, 256))
    total = float(hist.sum())
    if total > 0:
        probs = hist[hist > 0] / total
        entropy_val = float(-np.sum(probs * np.log2(probs)))
    else:
        entropy_val = 0.0

    lap = cv2.Laplacian(img_u8, cv2.CV_64F)
    laplacian_sharpness = float(np.var(lap))

    gx = cv2.Sobel(arr, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(arr, cv2.CV_64F, 0, 1, ksize=3)
    sobel_edge_strength = float(np.mean(np.sqrt(gx * gx + gy * gy)))

    noise_est = _immerkaer_noise_estimate(img_u8)

    return {
        "mean": round(mean_val, 3),
        "std": round(std_val, 3),
        "rms_contrast": round(rms_contrast, 3),
        "entropy": round(entropy_val, 3),
        "laplacian_sharpness": round(laplacian_sharpness, 3),
        "sobel_edge_strength": round(sobel_edge_strength, 3),
        "noise_estimate": round(noise_est, 3),
    }


def compute_modality_slice_metrics_df(
    ras_volumes: dict[str, np.ndarray],
    *,
    axis: int = 2,
    slice_idx: int | None = None,
) -> pd.DataFrame:
    """Compute original vs enhanced image-quality metrics table across modalities."""
    rows: list[dict[str, object]] = []
    for mod, vol in ras_volumes.items():
        idx = slice_idx if slice_idx is not None else vol.shape[axis] // 2
        idx = max(0, min(int(idx), vol.shape[axis] - 1))
        sl = extract_2d_slice(vol, axis=axis, slice_idx=idx)
        orig_u8 = normalize_slice_to_uint8(sl)
        enh_u8 = enhance_slice_for_display(sl)

        for variant, img_u8 in (("Original", orig_u8), ("Enhanced (Display Only)", enh_u8)):
            m = compute_slice_quality_metrics(img_u8)
            rows.append({"Modality": mod, "Image": variant, **m})

    return pd.DataFrame(rows)


def extract_2d_slice(vol_3d: np.ndarray, *, axis: int, slice_idx: int) -> np.ndarray:
    """Extract and orient a 2D anatomical slice for upright radiological viewing."""
    idx = max(0, min(int(slice_idx), vol_3d.shape[axis] - 1))
    if axis == 0:
        sl = vol_3d[idx, :, :]
    elif axis == 1:
        sl = vol_3d[:, idx, :]
    else:
        sl = vol_3d[:, :, idx]
    # Rotate 90 deg CCW so Superior/Anterior face upward nicely
    return np.rot90(sl, k=1)


def render_overlay_rgb(
    base_u8: np.ndarray,
    masks_2d: dict[str, np.ndarray] | None = None,
    *,
    enabled_regions: tuple[str, ...] = REGION_ORDER,
    opacity: float = 0.45,
    uncertainty_2d: np.ndarray | None = None,
) -> np.ndarray:
    """Blend BraTS region masks (WT yellow, TC red, ET blue) onto grayscale slice."""
    rgb = np.stack([base_u8, base_u8, base_u8], axis=-1).astype(np.float32)

    if masks_2d:
        alpha = float(np.clip(opacity, 0.0, 1.0))
        # Paint outer-to-inner (WT -> TC -> ET) so inner structures remain crisp
        for region in REGION_ORDER:
            if region not in enabled_regions:
                continue
            m = masks_2d.get(region)
            if m is None or not np.any(m):
                continue
            color = np.array(REGION_COLORS_RGB[region], dtype=np.float32)
            mask_b = np.asarray(m, dtype=bool)
            rgb[mask_b] = (1.0 - alpha) * rgb[mask_b] + alpha * color

    if uncertainty_2d is not None and np.any(uncertainty_2d > 0):
        # Overlay subtle cyan/magenta contour/tint where TTA variance is elevated
        u = np.asarray(uncertainty_2d, dtype=np.float32)
        u_max = float(np.percentile(u[u > 0], 99)) if np.any(u > 0) else 1.0
        u_norm = np.clip(u / max(u_max, 1e-6), 0.0, 1.0)
        hot = u_norm > 0.25
        if np.any(hot):
            cyan = np.array([6.0, 182.0, 212.0], dtype=np.float32)
            w = 0.55 * u_norm[hot, None]
            rgb[hot] = (1.0 - w) * rgb[hot] + w * cyan

    return np.clip(rgb, 0, 255).astype(np.uint8)
