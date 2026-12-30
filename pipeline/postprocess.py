"""Postprocessing, BraTS hierarchy enforcement, and volumetric quantification.

[REQ-POST-01] Enforce BraTS anatomical hierarchy: ET subset of TC subset of WT.
[REQ-POST-02] Remove tiny disconnected components (< min_voxels, default 50)
via scipy.ndimage and report count removed per region.
[REQ-POST-03] Compute region volume in mL using (dx * dy * dz) / 1000.0,
component count, and bounding box in mm (never report voxels alone).
[REQ-POST-04] Map masks from 128^3 crop space back to original volume space
preserving original affine and orientation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import nibabel as nib
import numpy as np
from scipy import ndimage

from pipeline.constants import (
    BRATS_EXPORT_LABELS,
    DEFAULT_MIN_COMPONENT_VOXELS,
    REGION_ORDER,
)
from pipeline.preprocess import CropMetadata

# 26-connectivity for 3D connected components
_CONN_26 = np.ones((3, 3, 3), dtype=int)


@dataclass
class RegionMetrics:
    """Quantitative metrics for one BraTS tumor subregion."""

    region: str
    volume_ml: float
    voxel_count: int
    component_count: int
    components_removed: int
    bbox_mm: tuple[float, float, float, float, float, float] | None  # (xmin,xmax,ymin,ymax,zmin,zmax)
    bbox_extent_mm: tuple[float, float, float] | None  # (dx_mm, dy_mm, dz_mm)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PostprocessResult:
    """Full postprocessed masks in 128^3, full RAS, and original NIfTI space."""

    masks_128: dict[str, np.ndarray]  # bool (128,128,128)
    masks_ras: dict[str, np.ndarray]  # bool ras_shape
    masks_orig: dict[str, np.ndarray]  # bool orig_shape
    combined_label_orig: np.ndarray  # uint8 orig_shape with BraTS labels 0,1,2,4
    uncertainty_ras: np.ndarray | None
    metrics: dict[str, RegionMetrics]
    hierarchy_voxels_fixed: int
    min_component_voxels: int
    voxel_spacing_mm: tuple[float, float, float]

    def to_metrics_dict(self) -> dict[str, Any]:
        return {
            "min_component_voxels": self.min_component_voxels,
            "hierarchy_voxels_fixed": self.hierarchy_voxels_fixed,
            "voxel_spacing_mm": list(self.voxel_spacing_mm),
            "regions": {k: v.to_dict() for k, v in self.metrics.items()},
        }


def enforce_brats_hierarchy(
    tc: np.ndarray,
    wt: np.ndarray,
    et: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Enforce ET inside TC inside WT by expanding parent regions where needed.

    Returns (tc_fixed, wt_fixed, et_fixed, voxels_adjusted).
    """
    tc_b = np.asarray(tc, dtype=bool)
    wt_b = np.asarray(wt, dtype=bool)
    et_b = np.asarray(et, dtype=bool)

    tc_fixed = np.logical_or(tc_b, et_b)
    wt_fixed = np.logical_or(wt_b, tc_fixed)

    fixed_tc_voxels = int(np.sum(tc_fixed & ~tc_b))
    fixed_wt_voxels = int(np.sum(wt_fixed & ~wt_b))
    total_fixed = fixed_tc_voxels + fixed_wt_voxels
    return tc_fixed, wt_fixed, et_b.copy(), total_fixed


def remove_small_components(
    mask: np.ndarray,
    min_voxels: int = DEFAULT_MIN_COMPONENT_VOXELS,
) -> tuple[np.ndarray, int, int]:
    """Remove 3D connected components smaller than min_voxels.

    Returns (cleaned_bool_mask, remaining_components, removed_components).
    """
    mask_b = np.asarray(mask, dtype=bool)
    if not np.any(mask_b):
        return np.zeros_like(mask_b, dtype=bool), 0, 0

    labeled, num_features = ndimage.label(mask_b, structure=_CONN_26)
    if num_features == 0:
        return np.zeros_like(mask_b, dtype=bool), 0, 0

    if min_voxels <= 1:
        return mask_b.copy(), int(num_features), 0

    counts = np.bincount(labeled.ravel())
    # Index 0 is background
    keep_labels = np.where(counts[1:] >= min_voxels)[0] + 1
    removed_count = int(num_features - len(keep_labels))
    remaining_count = int(len(keep_labels))

    if remaining_count == 0:
        return np.zeros_like(mask_b, dtype=bool), 0, removed_count

    cleaned = np.isin(labeled, keep_labels)
    return cleaned, remaining_count, removed_count


def compute_region_metrics(
    mask: np.ndarray,
    voxel_spacing_mm: tuple[float, float, float],
    *,
    region_name: str,
    components_removed: int = 0,
) -> RegionMetrics:
    """Compute volume in mL, connected component count, and mm bounding box."""
    mask_b = np.asarray(mask, dtype=bool)
    dx, dy, dz = (float(s) for s in voxel_spacing_mm)
    voxel_vol_ml = (dx * dy * dz) / 1000.0
    vox_count = int(np.sum(mask_b))
    vol_ml = float(vox_count * voxel_vol_ml)

    if vox_count == 0:
        return RegionMetrics(
            region=region_name,
            volume_ml=0.0,
            voxel_count=0,
            component_count=0,
            components_removed=components_removed,
            bbox_mm=None,
            bbox_extent_mm=None,
        )

    _, num_comp = ndimage.label(mask_b, structure=_CONN_26)
    coords = np.argwhere(mask_b)
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0) + 1

    bbox_mm = (
        float(mins[0] * dx),
        float(maxs[0] * dx),
        float(mins[1] * dy),
        float(maxs[1] * dy),
        float(mins[2] * dz),
        float(maxs[2] * dz),
    )
    extent_mm = (
        float((maxs[0] - mins[0]) * dx),
        float((maxs[1] - mins[1]) * dy),
        float((maxs[2] - mins[2]) * dz),
    )

    return RegionMetrics(
        region=region_name,
        volume_ml=vol_ml,
        voxel_count=vox_count,
        component_count=int(num_comp),
        components_removed=int(components_removed),
        bbox_mm=bbox_mm,
        bbox_extent_mm=extent_mm,
    )


def map_128_to_ras(arr_128: np.ndarray, crop_meta: CropMetadata) -> np.ndarray:
    """Place a 128^3 RAS crop array back into full RAS volume shape."""
    out_ras = np.zeros(crop_meta.ras_shape, dtype=arr_128.dtype)
    out_ras[crop_meta.src_slices] = arr_128[crop_meta.dst_slices]
    return out_ras


def map_ras_to_original(arr_ras: np.ndarray, crop_meta: CropMetadata) -> np.ndarray:
    """Invert RAS reorientation back to the input volume's original shape/axes."""
    restored = nib.orientations.apply_orientation(arr_ras, crop_meta.inv_ornt)
    if restored.shape != crop_meta.orig_shape:
        raise RuntimeError(
            f"Restored mask shape {restored.shape} does not match original shape {crop_meta.orig_shape}."
        )
    return np.ascontiguousarray(restored, dtype=arr_ras.dtype)


def map_mask_to_original_space(
    mask_128: np.ndarray,
    crop_meta: CropMetadata,
) -> tuple[np.ndarray, np.ndarray]:
    """Map a 128^3 mask to (full_ras_mask, original_space_mask)."""
    mask_ras = map_128_to_ras(mask_128, crop_meta)
    mask_orig = map_ras_to_original(mask_ras, crop_meta)
    return mask_ras, mask_orig


def build_combined_brats_mask(
    wt: np.ndarray,
    tc: np.ndarray,
    et: np.ndarray,
) -> np.ndarray:
    """Build single-volume BraTS integer label map (0=BG, 1=NCR/NET, 2=ED, 4=ET)."""
    out = np.zeros(wt.shape, dtype=np.uint8)
    out[np.asarray(wt, dtype=bool)] = BRATS_EXPORT_LABELS["ED"]
    out[np.asarray(tc, dtype=bool)] = BRATS_EXPORT_LABELS["NCR_NET"]
    out[np.asarray(et, dtype=bool)] = BRATS_EXPORT_LABELS["ET"]
    return out


def run_postprocessing(
    binary_128: dict[str, np.ndarray],
    crop_meta: CropMetadata,
    *,
    uncertainty_128: np.ndarray | None = None,
    min_component_voxels: int = DEFAULT_MIN_COMPONENT_VOXELS,
) -> PostprocessResult:
    """Execute hierarchy enforcement, small-component removal, metrics, and uncropping."""
    tc_h, wt_h, et_h, fixed_pre = enforce_brats_hierarchy(
        binary_128["TC"], binary_128["WT"], binary_128["ET"]
    )

    cleaned_128: dict[str, np.ndarray] = {}
    removed_counts: dict[str, int] = {}

    for region, arr in (("WT", wt_h), ("TC", tc_h), ("ET", et_h)):
        cleaned, _, n_removed = remove_small_components(arr, min_voxels=min_component_voxels)
        cleaned_128[region] = cleaned
        removed_counts[region] = n_removed

    # Guarantee strict ET <= TC <= WT invariant after independent component pruning
    tc_final = np.logical_and(cleaned_128["TC"], cleaned_128["WT"])
    et_final = np.logical_and(cleaned_128["ET"], tc_final)
    wt_final = cleaned_128["WT"]
    fixed_post = int(np.sum(cleaned_128["TC"] & ~tc_final) + np.sum(cleaned_128["ET"] & ~et_final))

    masks_128 = {"WT": wt_final, "TC": tc_final, "ET": et_final}
    masks_ras: dict[str, np.ndarray] = {}
    masks_orig: dict[str, np.ndarray] = {}
    metrics: dict[str, RegionMetrics] = {}

    for region in REGION_ORDER:
        m_ras, m_orig = map_mask_to_original_space(masks_128[region], crop_meta)
        masks_ras[region] = m_ras
        masks_orig[region] = m_orig
        metrics[region] = compute_region_metrics(
            m_ras,
            crop_meta.voxel_spacing,
            region_name=region,
            components_removed=removed_counts[region],
        )

    combined_orig = build_combined_brats_mask(
        masks_orig["WT"], masks_orig["TC"], masks_orig["ET"]
    )

    uncertainty_ras: np.ndarray | None = None
    if uncertainty_128 is not None:
        uncertainty_ras = map_128_to_ras(uncertainty_128.astype(np.float32), crop_meta)

    return PostprocessResult(
        masks_128=masks_128,
        masks_ras=masks_ras,
        masks_orig=masks_orig,
        combined_label_orig=combined_orig,
        uncertainty_ras=uncertainty_ras,
        metrics=metrics,
        hierarchy_voxels_fixed=fixed_pre + fixed_post,
        min_component_voxels=int(min_component_voxels),
        voxel_spacing_mm=crop_meta.voxel_spacing,
    )
