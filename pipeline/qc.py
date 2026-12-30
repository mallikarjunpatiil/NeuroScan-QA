"""Quality-Control (QC) Gate ("stop before inference") for NeuroScan QA.

[REQ-QC-01] Evaluates uploaded MRI modalities before preprocessing/inference.
[REQ-QC-02] Assigns PASS / WARN / FAIL status with plain-language explanations.
[REQ-QC-03] Any FAIL blocks inference unless explicitly overridden for research.
[REQ-QC-04] Missing modalities trigger WARN and note reduced confidence.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import nibabel as nib
import numpy as np
from scipy import ndimage

from pipeline.constants import CROP_SHAPE, MODALITIES
from pipeline.io import ModalityVolume, check_modality_consistency
from pipeline.preprocess import compute_brain_bbox, reorient_to_ras

Status = str  # "PASS" | "WARN" | "FAIL"


@dataclass
class QCCheckResult:
    """Result of a single QC check."""

    check_id: str
    name: str
    status: Status
    summary: str
    details: str
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QCReport:
    """Aggregated QC Gate output across all loaded modalities."""

    checks: list[QCCheckResult]
    overall_status: Status
    has_fail: bool
    has_warn: bool
    present_modalities: list[str]
    missing_modalities: list[str]
    brain_bbox_size_ras: tuple[int, int, int] | None = None

    @property
    def blocks_inference(self) -> bool:
        """True if one or more checks returned FAIL."""
        return self.has_fail

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_status": self.overall_status,
            "has_fail": self.has_fail,
            "has_warn": self.has_warn,
            "present_modalities": self.present_modalities,
            "missing_modalities": self.missing_modalities,
            "brain_bbox_size_ras": self.brain_bbox_size_ras,
            "checks": [c.to_dict() for c in self.checks],
        }


def _estimate_foreground_noise_ratio(data: np.ndarray) -> float:
    """Estimate normalized high-frequency noise using Immerkaer 2D operator.

    Operates on eroded foreground slices so skull-stripped 0-background borders
    do not bias the noise estimate.
    """
    finite = np.isfinite(data)
    fg = finite & (data > 0)
    if not np.any(fg):
        fg = finite & (data != 0)
    if np.sum(fg) < 64:
        return 0.0

    vals = data[fg]
    p10, p50, p90 = np.percentile(vals, [10.0, 50.0, 90.0])
    dyn_range = float(p90 - p10)
    signal_scale = max(dyn_range, float(abs(p50)))
    if signal_scale <= 1e-8:
        return 0.0

    # Pick central slices with substantial foreground
    z_counts = fg.sum(axis=(0, 1))
    valid_z = np.where(z_counts > 64)[0]
    if len(valid_z) == 0:
        return 0.0
    sample_zs = valid_z[np.linspace(0, len(valid_z) - 1, min(5, len(valid_z)), dtype=int)]

    kernel = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=np.float64)
    sigmas: list[float] = []
    for z in sample_zs:
        sl = data[:, :, int(z)].astype(np.float64)
        sl_fg = fg[:, :, int(z)]
        eroded = ndimage.binary_erosion(sl_fg, iterations=2)
        if np.sum(eroded) < 32:
            eroded = sl_fg
        resp = ndimage.convolve(np.where(finite[:, :, int(z)], sl, 0.0), kernel, mode="nearest")
        r_vals = np.abs(resp[eroded])
        if len(r_vals) > 0:
            sigma_est = float(1.4826 * np.median(r_vals) / 6.0)
            sigmas.append(sigma_est)

    if not sigmas:
        return 0.0
    return float(np.median(sigmas) / signal_scale)


def run_qc(
    volumes: dict[str, ModalityVolume],
    *,
    max_spacing_mm: float = 3.0,
    crop_shape: tuple[int, int, int] = CROP_SHAPE,
    bbox_fail_threshold: int = 176,
) -> QCReport:
    """Execute all pre-inference Quality Control checks on loaded modalities."""
    checks: list[QCCheckResult] = []
    present_modalities = [m for m in MODALITIES if m in volumes]
    missing_modalities = [m for m in MODALITIES if m not in volumes]

    # 0. Missing / empty modality check
    if not volumes:
        checks.append(
            QCCheckResult(
                check_id="QC-MOD",
                name="Modality Availability",
                status="FAIL",
                summary="No MRI modalities loaded.",
                details="Upload at least one BraTS-style NIfTI volume (T1, T1ce, T2, or FLAIR).",
            )
        )
        return QCReport(
            checks=checks,
            overall_status="FAIL",
            has_fail=True,
            has_warn=False,
            present_modalities=[],
            missing_modalities=list(MODALITIES),
        )

    if missing_modalities:
        checks.append(
            QCCheckResult(
                check_id="QC-MOD",
                name="Modality Availability",
                status="WARN",
                summary=f"Missing modality: {', '.join(missing_modalities)}. Confidence is reduced.",
                details=(
                    f"Present: {', '.join(present_modalities)}. Missing channel(s) "
                    f"({', '.join(missing_modalities)}) will be zero-filled after normalization. "
                    "Segmentation confidence is reduced (especially Enhancing Tumor when T1ce is absent)."
                ),
                metrics={"present": present_modalities, "missing": missing_modalities},
            )
        )
    else:
        checks.append(
            QCCheckResult(
                check_id="QC-MOD",
                name="Modality Availability",
                status="PASS",
                summary="All 4 canonical modalities (T1, T1ce, T2, FLAIR) present.",
                details="Complete multi-parametric input available.",
                metrics={"present": present_modalities, "missing": []},
            )
        )

    # 1. Cross-modality geometry consistency
    consistent, consistency_errors = check_modality_consistency(volumes)
    if not consistent:
        checks.append(
            QCCheckResult(
                check_id="QC-GEO",
                name="Modality Shape & Affine Alignment",
                status="FAIL",
                summary="Modalities do not share the same shape or affine matrix.",
                details=" ".join(consistency_errors),
            )
        )
    else:
        checks.append(
            QCCheckResult(
                check_id="QC-GEO",
                name="Modality Shape & Affine Alignment",
                status="PASS",
                summary="All provided modalities match in shape and affine geometry.",
                details=f"Verified shape {next(iter(volumes.values())).shape}.",
            )
        )

    # 2. NaN or Inf values
    nan_inf_issues: list[str] = []
    for mod, vol in volumes.items():
        n_nan = int(np.isnan(vol.data).sum())
        n_inf = int(np.isinf(vol.data).sum())
        if n_nan > 0 or n_inf > 0:
            nan_inf_issues.append(f"{mod}: {n_nan} NaN, {n_inf} Inf voxels")
    if nan_inf_issues:
        checks.append(
            QCCheckResult(
                check_id="QC-NAN",
                name="Finite Values (NaN / Inf)",
                status="FAIL",
                summary="Non-finite (NaN or Inf) voxel values detected.",
                details="; ".join(nan_inf_issues) + ". Corrupted intensities can destabilize normalization and inference.",
            )
        )
    else:
        checks.append(
            QCCheckResult(
                check_id="QC-NAN",
                name="Finite Values (NaN / Inf)",
                status="PASS",
                summary="No NaN or Inf voxel values detected.",
                details="All voxel intensities are finite.",
            )
        )

    # 3. Empty or near-empty volume
    empty_fails: list[str] = []
    empty_warns: list[str] = []
    for mod, vol in volumes.items():
        finite = np.isfinite(vol.data)
        nz_count = int(np.sum(finite & (vol.data != 0)))
        total = int(vol.data.size)
        nz_frac = nz_count / max(total, 1)
        std_val = float(np.std(vol.data[finite])) if np.any(finite) else 0.0
        if nz_count == 0 or std_val < 1e-8:
            empty_fails.append(f"{mod} (non-zero={nz_count}, std={std_val:.2e})")
        elif nz_frac < 0.005:
            empty_warns.append(f"{mod} (only {nz_frac * 100:.2f}% non-zero)")

    if empty_fails:
        checks.append(
            QCCheckResult(
                check_id="QC-EMPTY",
                name="Non-Empty Brain Volume",
                status="FAIL",
                summary="Empty or constant-intensity volume detected.",
                details="Affected modalities: " + "; ".join(empty_fails) + ".",
            )
        )
    elif empty_warns:
        checks.append(
            QCCheckResult(
                check_id="QC-EMPTY",
                name="Non-Empty Brain Volume",
                status="WARN",
                summary="Near-empty volume detected (<0.5% non-zero voxels).",
                details="Affected modalities: " + "; ".join(empty_warns) + ".",
            )
        )
    else:
        checks.append(
            QCCheckResult(
                check_id="QC-EMPTY",
                name="Non-Empty Brain Volume",
                status="PASS",
                summary="All loaded volumes contain substantial brain signal.",
                details="Non-zero voxel fraction and signal variance are within expected bounds.",
            )
        )

    # 4. Extreme intensity outliers
    outlier_fails: list[str] = []
    outlier_warns: list[str] = []
    for mod, vol in volumes.items():
        finite_nz = vol.data[np.isfinite(vol.data) & (vol.data != 0)]
        if finite_nz.size < 16:
            continue
        med = float(np.median(finite_nz))
        mad = float(np.median(np.abs(finite_nz - med))) * 1.4826
        p99 = float(np.percentile(finite_nz, 99.0))
        p01 = float(np.percentile(finite_nz, 1.0))
        vmax = float(np.max(finite_nz))
        vmin = float(np.min(finite_nz))
        robust_z_max = (vmax - med) / max(mad, 1e-6)
        robust_z_min = (med - vmin) / max(mad, 1e-6)
        ratio_hi = vmax / max(abs(p99), 1e-6) if p99 > 0 else 1.0

        if robust_z_max > 100.0 or robust_z_min > 100.0 or ratio_hi > 50.0:
            outlier_fails.append(
                f"{mod} (max={vmax:.2f}, p99={p99:.2f}, robust_z={max(robust_z_max, robust_z_min):.1f})"
            )
        elif robust_z_max > 40.0 or ratio_hi > 15.0 or (vmin < 0 and p01 >= 0):
            outlier_warns.append(
                f"{mod} (min={vmin:.2f}, max={vmax:.2f}, p99={p99:.2f})"
            )

    if outlier_fails:
        checks.append(
            QCCheckResult(
                check_id="QC-OUTLIER",
                name="Intensity Outlier Check",
                status="FAIL",
                summary="Extreme intensity spikes/outliers detected.",
                details="; ".join(outlier_fails) + ". Severe spikes skew z-score normalization.",
            )
        )
    elif outlier_warns:
        checks.append(
            QCCheckResult(
                check_id="QC-OUTLIER",
                name="Intensity Outlier Check",
                status="WARN",
                summary="Moderate intensity outliers or negative values detected.",
                details="; ".join(outlier_warns) + ".",
            )
        )
    else:
        checks.append(
            QCCheckResult(
                check_id="QC-OUTLIER",
                name="Intensity Outlier Check",
                status="PASS",
                summary="Intensity distributions have no extreme outliers.",
                details="Checked robust z-scores and 99th-percentile ratios across non-zero voxels.",
            )
        )

    # 5. Voxel spacing & anisotropy (> 3 mm check)
    ref_vol = next(iter(volumes.values()))
    spacing = ref_vol.voxel_spacing
    max_sp = float(max(spacing))
    min_sp = float(min(spacing))
    aniso_ratio = max_sp / max(min_sp, 1e-6)

    if max_sp > max_spacing_mm:
        checks.append(
            QCCheckResult(
                check_id="QC-SPACING",
                name="Voxel Spacing & Anisotropy",
                status="FAIL",
                summary=f"Voxel spacing exceeds {max_spacing_mm:.1f} mm (max={max_sp:.2f} mm).",
                details=(
                    f"Spacing is ({spacing[0]:.2f}, {spacing[1]:.2f}, {spacing[2]:.2f}) mm "
                    f"(anisotropy ratio {aniso_ratio:.2f}x). Because preprocessing preserves native spacing "
                    "without resampling, thick slices (>3 mm) degrade 3D convolutional segmentation."
                ),
                metrics={"spacing_mm": spacing, "anisotropy_ratio": aniso_ratio},
            )
        )
    elif aniso_ratio > 2.5:
        checks.append(
            QCCheckResult(
                check_id="QC-SPACING",
                name="Voxel Spacing & Anisotropy",
                status="WARN",
                summary=f"Anisotropic voxel spacing ({aniso_ratio:.2f}x ratio).",
                details=(
                    f"Spacing is ({spacing[0]:.2f}, {spacing[1]:.2f}, {spacing[2]:.2f}) mm. "
                    "Volumetrics remain accurate via mm^3 scaling, though 3D features may stretch."
                ),
                metrics={"spacing_mm": spacing, "anisotropy_ratio": aniso_ratio},
            )
        )
    else:
        checks.append(
            QCCheckResult(
                check_id="QC-SPACING",
                name="Voxel Spacing & Anisotropy",
                status="PASS",
                summary=f"Voxel spacing within limits ({spacing[0]:.2f} x {spacing[1]:.2f} x {spacing[2]:.2f} mm).",
                details=f"Max spacing {max_sp:.2f} mm <= {max_spacing_mm:.1f} mm; anisotropy {aniso_ratio:.2f}x.",
                metrics={"spacing_mm": spacing, "anisotropy_ratio": aniso_ratio},
            )
        )

    # 6. Orientation check (RAS & obliquity)
    aff_3x3 = ref_vol.affine[:3, :3]
    det = float(np.linalg.det(aff_3x3))
    axcodes = ref_vol.axcodes
    col_norms = np.linalg.norm(aff_3x3, axis=0)
    # Cosine between each affine column and its dominant cardinal axis
    if np.all(col_norms > 1e-6):
        normed_cols = aff_3x3 / col_norms[None, :]
        max_cos_per_col = np.max(np.abs(normed_cols), axis=0)
        max_obliquity_deg = float(np.degrees(np.arccos(np.clip(np.min(max_cos_per_col), -1.0, 1.0))))
    else:
        max_obliquity_deg = 90.0

    if abs(det) < 1e-6 or "?" in axcodes or max_obliquity_deg > 15.0:
        checks.append(
            QCCheckResult(
                check_id="QC-ORIENT",
                name="Anatomical Orientation (RAS)",
                status="FAIL",
                summary=f"Unexpected or invalid orientation ({''.join(axcodes)}, obliquity {max_obliquity_deg:.1f}°).",
                details=(
                    f"Affine determinant={det:.4g}, axis codes={axcodes}, max obliquity={max_obliquity_deg:.1f}°. "
                    "Corrupted, singular, or strongly oblique affines risk left-right or anatomical misregistration."
                ),
                metrics={"axcodes": axcodes, "obliquity_deg": max_obliquity_deg, "det": det},
            )
        )
    elif axcodes != ("R", "A", "S") or max_obliquity_deg > 2.0:
        checks.append(
            QCCheckResult(
                check_id="QC-ORIENT",
                name="Anatomical Orientation (RAS)",
                status="WARN",
                summary=f"Input orientation is {''.join(axcodes)} (non-RAS); will reorient to RAS.",
                details=(
                    f"Detected axis codes {axcodes} (obliquity {max_obliquity_deg:.1f}°). "
                    "Preprocessing reorients to RAS, but please visually confirm L/R orientation."
                ),
                metrics={"axcodes": axcodes, "obliquity_deg": max_obliquity_deg, "det": det},
            )
        )
    else:
        checks.append(
            QCCheckResult(
                check_id="QC-ORIENT",
                name="Anatomical Orientation (RAS)",
                status="PASS",
                summary="Canonical RAS orientation verified.",
                details=f"Axis codes={axcodes}, obliquity={max_obliquity_deg:.1f}°.",
                metrics={"axcodes": axcodes, "obliquity_deg": max_obliquity_deg, "det": det},
            )
        )

    # 7. Brain bounding box vs 128^3 crop
    bbox_size: tuple[int, int, int] | None = None
    if abs(det) >= 1e-6 and "?" not in axcodes:
        ras_vols = {}
        for mod, vol in volumes.items():
            d_ras, *_ = reorient_to_ras(vol.data, vol.affine)
            ras_vols[mod] = d_ras
        bbox = compute_brain_bbox(ras_vols)
        bbox_size = (
            bbox[0][1] - bbox[0][0],
            bbox[1][1] - bbox[1][0],
            bbox[2][1] - bbox[2][0],
        )
        max_dim = max(bbox_size)
        if max_dim > bbox_fail_threshold:
            checks.append(
                QCCheckResult(
                    check_id="QC-BBOX",
                    name="Brain Bounding Box vs 128³ Crop",
                    status="FAIL",
                    summary=f"Brain bounding box {bbox_size} far exceeds {crop_shape} crop.",
                    details=(
                        f"Brain extent in RAS is {bbox_size} voxels (>{bbox_fail_threshold}). "
                        "A 128³ centred crop will truncate substantial peripheral brain tissue and could cut off tumor."
                    ),
                    metrics={"bbox_size_ras": bbox_size, "crop_shape": crop_shape},
                )
            )
        elif any(b > c for b, c in zip(bbox_size, crop_shape)):
            checks.append(
                QCCheckResult(
                    check_id="QC-BBOX",
                    name="Brain Bounding Box vs 128³ Crop",
                    status="WARN",
                    summary=f"Brain bounding box {bbox_size} exceeds {crop_shape} crop; outer regions may clip.",
                    details=(
                        f"Brain extent in RAS is {bbox_size} voxels. "
                        "Because preprocessing crops around the brain centre without resizing, peripheral tumor regions could be cut off."
                    ),
                    metrics={"bbox_size_ras": bbox_size, "crop_shape": crop_shape},
                )
            )
        else:
            checks.append(
                QCCheckResult(
                    check_id="QC-BBOX",
                    name="Brain Bounding Box vs 128³ Crop",
                    status="PASS",
                    summary=f"Brain bounding box {bbox_size} fits inside {crop_shape} crop.",
                    details="No peripheral brain truncation expected during centred cropping.",
                    metrics={"bbox_size_ras": bbox_size, "crop_shape": crop_shape},
                )
            )
    else:
        checks.append(
            QCCheckResult(
                check_id="QC-BBOX",
                name="Brain Bounding Box vs 128³ Crop",
                status="WARN",
                summary="Could not verify RAS bounding box due to invalid orientation.",
                details="Fix orientation errors before relying on bounding box dimensions.",
            )
        )

    # 8. Noise estimate
    noise_ratios: dict[str, float] = {}
    for mod, vol in volumes.items():
        noise_ratios[mod] = _estimate_foreground_noise_ratio(vol.data)
    worst_mod = max(noise_ratios, key=lambda k: noise_ratios[k])
    worst_noise = noise_ratios[worst_mod]

    if worst_noise > 0.30:
        checks.append(
            QCCheckResult(
                check_id="QC-NOISE",
                name="Image Noise Estimate",
                status="FAIL",
                summary=f"Very high noise estimate in {worst_mod} (ratio={worst_noise:.3f}).",
                details=(
                    f"Per-modality normalized noise ratios: { {k: round(v, 3) for k, v in noise_ratios.items()} }. "
                    "Severe noise (>0.30) can obscure tumor boundaries or trigger false detections."
                ),
                metrics={"noise_ratios": noise_ratios},
            )
        )
    elif worst_noise > 0.15:
        checks.append(
            QCCheckResult(
                check_id="QC-NOISE",
                name="Image Noise Estimate",
                status="WARN",
                summary=f"Elevated noise detected in {worst_mod} (ratio={worst_noise:.3f}).",
                details=f"Per-modality noise ratios: { {k: round(v, 3) for k, v in noise_ratios.items()} }.",
                metrics={"noise_ratios": noise_ratios},
            )
        )
    else:
        checks.append(
            QCCheckResult(
                check_id="QC-NOISE",
                name="Image Noise Estimate",
                status="PASS",
                summary=f"Noise levels acceptable (max ratio={worst_noise:.3f} in {worst_mod}).",
                details=f"Per-modality noise ratios: { {k: round(v, 3) for k, v in noise_ratios.items()} }.",
                metrics={"noise_ratios": noise_ratios},
            )
        )

    has_fail = any(c.status == "FAIL" for c in checks)
    has_warn = any(c.status == "WARN" for c in checks)
    overall: Status = "FAIL" if has_fail else ("WARN" if has_warn else "PASS")

    return QCReport(
        checks=checks,
        overall_status=overall,
        has_fail=has_fail,
        has_warn=has_warn,
        present_modalities=present_modalities,
        missing_modalities=missing_modalities,
        brain_bbox_size_ras=bbox_size,
    )
