"""MRI preprocessing pipeline for NeuroScan QA.

[REQ-PRE-01] Reorient volumes to canonical RAS orientation using nibabel.
[REQ-PRE-02] Crop or pad to 128x128x128 centred on the brain bounding box
without resampling/resizing, preserving original voxel spacing in mm.
[REQ-PRE-03] Apply z-score normalization over non-zero voxels only.
[REQ-PRE-04] Zero-fill missing modalities after normalization and build the
(1, 4, 128, 128, 128) tensor in the ONNX session's expected dtype.
[REQ-PRE-05] Retain reversible crop/pad and orientation metadata to map
segmentation masks back into original volume space.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import nibabel as nib

from pipeline.constants import CROP_SHAPE, MODALITIES
from pipeline.io import ModalityVolume

RAS_AXCODES: tuple[str, str, str] = ("R", "A", "S")


@dataclass
class CropMetadata:
    """Reversible spatial mapping between 128^3 model space and original space."""

    orig_shape: tuple[int, int, int]
    ras_shape: tuple[int, int, int]
    orig_affine: np.ndarray
    ras_affine: np.ndarray
    voxel_spacing: tuple[float, float, float]
    orig_ornt: np.ndarray
    ras_ornt: np.ndarray
    fwd_ornt: np.ndarray
    inv_ornt: np.ndarray
    src_slices: tuple[slice, slice, slice]
    dst_slices: tuple[slice, slice, slice]
    brain_bbox_ras: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
    brain_bbox_size: tuple[int, int, int]


@dataclass
class PreprocessedBatch:
    """Preprocessed 4-channel tensor and spatial/channel metadata."""

    tensor: np.ndarray  # shape (1, 4, 128, 128, 128)
    crop_meta: CropMetadata
    ras_volumes: dict[str, np.ndarray]  # 3D RAS volumes (for display/metrics)
    cropped_ras_volumes: dict[str, np.ndarray]  # 128^3 unnormalized RAS per modality
    present_modalities: list[str]
    missing_modalities: list[str]


def reorient_to_ras(
    data: np.ndarray,
    affine: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reorient a 3D volume and its affine to canonical RAS orientation.

    Returns:
        (data_ras, affine_ras, orig_ornt, ras_ornt, fwd_ornt, inv_ornt)
    """
    orig_ornt = nib.io_orientation(affine)
    ras_ornt = nib.orientations.axcodes2ornt(RAS_AXCODES)
    fwd_ornt = nib.orientations.ornt_transform(orig_ornt, ras_ornt)
    inv_ornt = nib.orientations.ornt_transform(ras_ornt, orig_ornt)

    data_ras = np.ascontiguousarray(
        nib.orientations.apply_orientation(data, fwd_ornt), dtype=np.float32
    )
    affine_ras = affine @ nib.orientations.inv_ornt_aff(fwd_ornt, data.shape)
    return data_ras, affine_ras, orig_ornt, ras_ornt, fwd_ornt, inv_ornt


def compute_brain_bbox(
    volumes_ras: dict[str, np.ndarray],
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Compute inclusive-exclusive bounding box of non-zero brain voxels in RAS.

    Returns ((x0, x1), (y0, y1), (z0, z1)). Falls back to full volume extent if empty.
    """
    if not volumes_ras:
        raise ValueError("Cannot compute brain bounding box from empty modality dict.")
    first = next(iter(volumes_ras.values()))
    shape = first.shape
    fg = np.zeros(shape, dtype=bool)
    for arr in volumes_ras.values():
        finite = np.isfinite(arr)
        fg |= finite & (arr > 0)

    if not np.any(fg):
        # Fallback to any non-zero finite voxel (e.g. negative values)
        for arr in volumes_ras.values():
            finite = np.isfinite(arr)
            fg |= finite & (arr != 0)

    if not np.any(fg):
        return (0, shape[0]), (0, shape[1]), (0, shape[2])

    coords = np.argwhere(fg)
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0) + 1
    return (
        (int(mins[0]), int(maxs[0])),
        (int(mins[1]), int(maxs[1])),
        (int(mins[2]), int(maxs[2])),
    )


def compute_crop_pad_slices(
    vol_shape: tuple[int, int, int],
    bbox: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
    target_shape: tuple[int, int, int] = CROP_SHAPE,
) -> tuple[tuple[slice, slice, slice], tuple[slice, slice, slice]]:
    """Compute reversible source and destination slices for centred crop/pad.

    Does NOT resize or resample, preserving voxel spacing in mm.
    """
    src_slices: list[slice] = []
    dst_slices: list[slice] = []

    for dim_size, (b0, b1), tgt in zip(vol_shape, bbox, target_shape):
        center = (b0 + b1) // 2
        ideal_start = center - (tgt // 2)
        ideal_end = ideal_start + tgt

        src_start = max(0, ideal_start)
        src_end = min(dim_size, ideal_end)

        dst_start = src_start - ideal_start
        dst_end = dst_start + (src_end - src_start)

        src_slices.append(slice(int(src_start), int(src_end)))
        dst_slices.append(slice(int(dst_start), int(dst_end)))

    return (
        (src_slices[0], src_slices[1], src_slices[2]),
        (dst_slices[0], dst_slices[1], dst_slices[2]),
    )


def apply_crop_pad(
    data_ras: np.ndarray,
    src_slices: tuple[slice, slice, slice],
    dst_slices: tuple[slice, slice, slice],
    target_shape: tuple[int, int, int] = CROP_SHAPE,
) -> np.ndarray:
    """Apply precomputed crop/pad slices to produce a target_shape array."""
    out = np.zeros(target_shape, dtype=np.float32)
    out[dst_slices] = data_ras[src_slices]
    return out


def zscore_nonzero(volume: np.ndarray) -> np.ndarray:
    """Apply z-score normalization over non-zero finite voxels only.

    Zero voxels remain exactly 0.0. Non-finite voxels are set to 0.0.
    """
    arr = np.asarray(volume, dtype=np.float32)
    out = np.zeros_like(arr, dtype=np.float32)
    mask = np.isfinite(arr) & (arr != 0)
    if not np.any(mask):
        return out

    vals = arr[mask]
    mean = float(np.mean(vals))
    std = float(np.std(vals))
    if std <= 1e-8:
        out[mask] = 0.0
    else:
        out[mask] = (vals - mean) / std
    return out


def resolve_numpy_dtype(onnx_type_str: str | None) -> np.dtype:
    """Map an ONNX Runtime input type string to the corresponding NumPy dtype."""
    if not onnx_type_str:
        return np.dtype(np.float16)
    lower = onnx_type_str.lower()
    if "float16" in lower:
        return np.dtype(np.float16)
    if "float" in lower or "float32" in lower:
        return np.dtype(np.float32)
    if "double" in lower or "float64" in lower:
        return np.dtype(np.float64)
    return np.dtype(np.float32)


def build_model_input(
    volumes: dict[str, ModalityVolume],
    *,
    expected_onnx_type: str = "tensor(float16)",
    target_shape: tuple[int, int, int] = CROP_SHAPE,
) -> PreprocessedBatch:
    """Reorient, centre-crop/pad to 128^3, z-score non-zero voxels, and stack channels.

    Channel order is canonical: ("T1", "T1ce", "T2", "FLAIR").
    Missing modalities are zero-filled after normalization.
    """
    if not volumes:
        raise ValueError("Cannot preprocess empty modality collection.")

    present_modalities = [m for m in MODALITIES if m in volumes]
    missing_modalities = [m for m in MODALITIES if m not in volumes]
    if not present_modalities:
        raise ValueError(
            f"None of the expected modalities {MODALITIES} were found in {list(volumes.keys())}."
        )

    ref_mod = present_modalities[0]
    ref_vol = volumes[ref_mod]

    ras_volumes: dict[str, np.ndarray] = {}
    ref_ras_affine: np.ndarray | None = None
    ref_ornt_tuple = None

    for mod in present_modalities:
        vol = volumes[mod]
        data_ras, affine_ras, orig_ornt, ras_ornt, fwd_ornt, inv_ornt = reorient_to_ras(
            vol.data, vol.affine
        )
        ras_volumes[mod] = data_ras
        if mod == ref_mod:
            ref_ras_affine = affine_ras
            ref_ornt_tuple = (orig_ornt, ras_ornt, fwd_ornt, inv_ornt)

    assert ref_ras_affine is not None and ref_ornt_tuple is not None
    orig_ornt, ras_ornt, fwd_ornt, inv_ornt = ref_ornt_tuple

    bbox_ras = compute_brain_bbox(ras_volumes)
    bbox_size = (
        bbox_ras[0][1] - bbox_ras[0][0],
        bbox_ras[1][1] - bbox_ras[1][0],
        bbox_ras[2][1] - bbox_ras[2][0],
    )
    ras_shape = ras_volumes[ref_mod].shape
    src_slices, dst_slices = compute_crop_pad_slices(
        ras_shape, bbox_ras, target_shape=target_shape
    )

    ras_spacing = tuple(
        float(np.linalg.norm(ref_ras_affine[:3, i])) for i in range(3)
    )

    crop_meta = CropMetadata(
        orig_shape=ref_vol.shape,
        ras_shape=(int(ras_shape[0]), int(ras_shape[1]), int(ras_shape[2])),
        orig_affine=ref_vol.affine.copy(),
        ras_affine=ref_ras_affine.copy(),
        voxel_spacing=(ras_spacing[0], ras_spacing[1], ras_spacing[2]),
        orig_ornt=orig_ornt,
        ras_ornt=ras_ornt,
        fwd_ornt=fwd_ornt,
        inv_ornt=inv_ornt,
        src_slices=src_slices,
        dst_slices=dst_slices,
        brain_bbox_ras=bbox_ras,
        brain_bbox_size=bbox_size,
    )

    np_dtype = resolve_numpy_dtype(expected_onnx_type)
    channels = np.zeros((1, len(MODALITIES), *target_shape), dtype=np_dtype)
    cropped_ras_volumes: dict[str, np.ndarray] = {}

    for idx, mod in enumerate(MODALITIES):
        if mod in ras_volumes:
            cropped = apply_crop_pad(
                ras_volumes[mod], src_slices, dst_slices, target_shape=target_shape
            )
            cropped_ras_volumes[mod] = cropped
            normed = zscore_nonzero(cropped)
            channels[0, idx] = normed.astype(np_dtype)
        else:
            # Missing modality: zero-filled after normalization
            channels[0, idx] = np.zeros(target_shape, dtype=np_dtype)

    return PreprocessedBatch(
        tensor=channels,
        crop_meta=crop_meta,
        ras_volumes=ras_volumes,
        cropped_ras_volumes=cropped_ras_volumes,
        present_modalities=present_modalities,
        missing_modalities=missing_modalities,
    )
