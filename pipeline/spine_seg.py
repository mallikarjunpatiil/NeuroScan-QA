"""Classical sagittal lumbar spine vertebral-body segmentation demo helper.

IMPORTANT: This is an image-processing heuristic (CSF-canal anchoring + local
contrast/gradient vertebra extraction) clearly labeled as a DEMO placeholder
when a trained Spine 3D U-Net ONNX model (e.g. skaliy/spine-segmentation) is
not supplied. It is NOT a medical device and NOT clinically validated.
"""

from __future__ import annotations

import io
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage


def segment_sagittal_vertebrae_heuristic(gray_u8: np.ndarray) -> np.ndarray:
    """Detect lumbar vertebral bodies immediately anterior to the bright CSF canal.

    Returns a boolean 2D mask matching gray_u8.shape.
    """
    img = cv2.GaussianBlur(np.asarray(gray_u8, dtype=np.uint8), (5, 5), 0)
    h, w = img.shape

    # 1. Locate the bright vertical CSF / spinal canal centerline (middle 30%-75% of X)
    x_lo, x_hi = int(w * 0.35), int(w * 0.72)
    y_lo, y_hi = int(h * 0.08), int(h * 0.85)
    # Enhance narrow vertical bright structures
    vert_score = img.astype(np.float32)
    canal_x = np.full(h, -1, dtype=np.int32)
    for y in range(y_lo, y_hi):
        row = vert_score[y, x_lo:x_hi]
        # Weighted toward high intensity (CSF on STIR/T2 is very bright)
        best_x = int(np.argmax(row)) + x_lo
        if row[best_x - x_lo] > np.percentile(img[y_lo:y_hi, x_lo:x_hi], 85):
            canal_x[y] = best_x

    valid_y = np.where(canal_x > 0)[0]
    if len(valid_y) < h * 0.25:
        return np.zeros((h, w), dtype=bool)

    # Smooth CSF canal curve with a 3rd-order polynomial
    poly = np.polyfit(valid_y, canal_x[valid_y], deg=3)
    smooth_canal = np.polyval(poly, np.arange(h))

    # 2. Sample vertebral column strip strictly anterior (left) of CSF canal
    col_mask = np.zeros((h, w), dtype=bool)
    body_w_min = int(w * 0.145)
    gap_from_canal = int(w * 0.018)
    for y in range(int(h * 0.06), int(h * 0.90)):
        cx = int(round(smooth_canal[y]))
        x1 = max(0, cx - gap_from_canal)
        x0 = max(0, x1 - body_w_min)
        col_mask[y, x0:x1] = True

    strip_vals = img[col_mask].astype(np.float32)
    if strip_vals.size < 100:
        return np.zeros((h, w), dtype=bool)

    # 3. Separate darker/textured vertebral bodies from bright horizontal discs & dark margins
    row_mean = np.zeros(h, dtype=np.float32)
    row_std = np.zeros(h, dtype=np.float32)
    for y in range(int(h * 0.06), int(h * 0.90)):
        cx = int(round(smooth_canal[y]))
        x1 = max(0, cx - gap_from_canal)
        x0 = max(0, x1 - body_w_min)
        if x1 > x0:
            r_vals = img[y, x0:x1].astype(np.float32)
            row_mean[y] = float(np.mean(r_vals))
            row_std[y] = float(np.std(r_vals))

    # Compute horizontal bright-band (disc) score using vertical Sobel + local row intensity
    smooth_row = ndimage.gaussian_filter1d(row_mean, sigma=2.0)
    # Local bright peaks across the vertical spine axis mark intervertebral discs
    local_base = ndimage.uniform_filter1d(smooth_row, size=max(25, h // 12))
    disc_like = (smooth_row - local_base) > 9.0

    # Vertebral endplates are sharp horizontal dark lines flanking discs
    gy = np.abs(cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3))
    gy_row = np.zeros(h, dtype=np.float32)
    for y in range(int(h * 0.06), int(h * 0.90)):
        cx = int(round(smooth_canal[y]))
        x1 = max(0, cx - gap_from_canal)
        x0 = max(0, x1 - body_w_min)
        if x1 > x0:
            gy_row[y] = float(np.mean(gy[y, x0:x1]))
    gy_smooth = ndimage.gaussian_filter1d(gy_row, sigma=1.5)
    endplate_thresh = float(np.percentile(gy_smooth[int(h * 0.08):int(h * 0.85)], 78))
    endplate_like = gy_smooth > endplate_thresh

    # Candidate vertebral body mask inside the anterior column
    v_band = col_mask & (img > float(np.percentile(strip_vals, 15)))
    # Carve out bright intervertebral discs and horizontal endplates
    row_cut = disc_like | endplate_like
    v_band[row_cut, :] = False

    # Refine each vertebra block cleanly with morphological opening/closing
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    mask_u8 = (v_band.astype(np.uint8)) * 255
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, k_open)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k_close)

    # Filter connected components to plausible rectangular lumbar vertebral bodies
    labeled, num = ndimage.label(mask_u8 > 0)
    final_mask = np.zeros((h, w), dtype=bool)
    min_area = int(h * w * 0.005)
    max_area = int(h * w * 0.045)
    kept: list[tuple[int, int]] = []  # (centroid_y, label_id)

    for lbl in range(1, num + 1):
        comp = labeled == lbl
        area = int(comp.sum())
        if area < min_area or area > max_area:
            continue
        ys, xs = np.where(comp)
        bh = int(ys.max() - ys.min() + 1)
        bw = int(xs.max() - xs.min() + 1)
        aspect = bw / max(bh, 1)
        if 0.6 <= aspect <= 2.4:
            kept.append((int(ys.mean()), lbl))

    # Keep up to 6 largest/cleanest lumbar-sacral bodies ordered top-to-bottom
    kept.sort(key=lambda t: t[0])
    for _, lbl in kept[:6]:
        # Fill internal holes inside each vertebral body for crisp solid blocks
        filled = ndimage.binary_fill_holes(labeled == lbl)
        final_mask |= filled

    return final_mask


def render_spine_3panel_png(
    gray_u8: np.ndarray,
    mask_2d: np.ndarray,
    *,
    case_label: str = "Spine MRI",
    modality: str = "STIR",
) -> bytes:
    """Render Slide-11 style dark-navy 3-panel Spine MRI snapshot PNG."""
    orig = np.asarray(gray_u8, dtype=np.uint8)
    mask_b = np.asarray(mask_2d, dtype=bool)
    voxels = int(mask_b.sum())

    overlay = np.stack([orig, orig, orig], axis=-1).astype(np.float32)
    if np.any(mask_b):
        red = np.array([220.0, 38.0, 38.0], dtype=np.float32)
        overlay[mask_b] = 0.25 * overlay[mask_b] + 0.75 * red
    overlay_u8 = np.clip(overlay, 0, 255).astype(np.uint8)
    binary_u8 = (mask_b.astype(np.uint8)) * 255

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.6), dpi=150)
    fig.patch.set_facecolor("#0F172A")

    axes[0].imshow(orig, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(
        f"{modality} Original MRI\n{case_label}",
        color="#E2E8F0",
        fontsize=10,
        pad=8,
    )
    axes[0].axis("off")

    axes[1].imshow(overlay_u8)
    axes[1].set_title(
        f"{modality} + Red Spine Overlay\n(CV Demo Heuristic — Not 3D U-Net)",
        color="#93C5FD",
        fontsize=10,
        pad=8,
    )
    axes[1].axis("off")

    axes[2].imshow(binary_u8, cmap="gray", vmin=0, vmax=255)
    axes[2].set_title(
        f"Segmented Spine Mask\n(Pixels/Voxels: {voxels:,})",
        color="#86EFAC",
        fontsize=10,
        pad=8,
    )
    axes[2].axis("off")

    fig.suptitle(
        f"Spine MRI Segmentation — {case_label} [{modality}]  |  DEMO HEURISTIC",
        color="#60A5FA",
        fontsize=12,
        fontweight="bold",
        y=0.96,
    )
    plt.subplots_adjust(left=0.02, right=0.98, top=0.79, bottom=0.04, wspace=0.04)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()
