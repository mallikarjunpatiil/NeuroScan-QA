"""NIfTI-1 input handling, header inspection, consistency checks, and hashing.

[REQ-IO-01] Accept .nii and .nii.gz only. Reject other extensions cleanly.
[REQ-IO-02] Process uploaded files in memory only; never persist uploads to disk.
[REQ-IO-03] Preserve affine/header geometry (RAS check, mm spacing as source of truth).
[REQ-IO-04] Compute SHA-256 hash of each input file for audit traceability.
[REQ-PRIV-02] Strip/ignore free-text header fields (descrip, aux_file, db_name)
so potential patient identifiers are never surfaced.
"""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import hashlib
import io
from typing import Iterable

import nibabel as nib
import numpy as np

ALLOWED_EXTENSIONS: tuple[str, ...] = (".nii.gz", ".nii")


@dataclass
class ModalityVolume:
    """In-memory representation of one MRI modality volume and its geometry."""

    modality: str
    filename: str
    sha256: str
    data: np.ndarray  # float32 3D array in original orientation
    affine: np.ndarray  # (4, 4) float64 affine matrix
    voxel_spacing: tuple[float, float, float]  # (dx, dy, dz) in mm
    shape: tuple[int, int, int]
    dtype: str
    axcodes: tuple[str, str, str]
    is_synthetic: bool = False


def compute_sha256(raw_bytes: bytes) -> str:
    """Return lowercase hexadecimal SHA-256 digest for raw bytes."""
    return hashlib.sha256(raw_bytes).hexdigest()


def validate_nifti_filename(filename: str) -> str:
    """Validate that filename ends with .nii or .nii.gz (case-insensitive).

    Returns normalized extension ('.nii.gz' or '.nii') or raises ValueError.
    """
    if not filename or not isinstance(filename, str):
        raise ValueError("Missing filename. Only .nii and .nii.gz files are accepted.")
    lower = filename.strip().lower()
    for ext in ALLOWED_EXTENSIONS:
        if lower.endswith(ext):
            return ext
    raise ValueError(
        f"Unsupported file type for '{filename}'. Only NIfTI-1 files (.nii or .nii.gz) are accepted."
    )


def _load_nifti_image_in_memory(filename: str, raw_bytes: bytes) -> nib.Nifti1Image:
    """Parse a .nii or .nii.gz byte buffer in memory via nibabel."""
    ext = validate_nifti_filename(filename)
    if not raw_bytes:
        raise ValueError(f"Uploaded file '{filename}' is empty (0 bytes).")

    try:
        if ext == ".nii.gz":
            decompressed = gzip.decompress(raw_bytes)
            bio = io.BytesIO(decompressed)
        else:
            bio = io.BytesIO(raw_bytes)
        fh = nib.FileHolder(fileobj=bio)
        img = nib.Nifti1Image.from_file_map({"header": fh, "image": fh})
        # Force array decode in memory while BytesIO is live
        _ = img.dataobj
        arr = np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32)
        return nib.Nifti1Image(arr, img.affine, header=img.header)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(
            f"Could not parse '{filename}' as a valid NIfTI-1 volume ({type(exc).__name__}: {exc})."
        ) from exc


def load_nifti_from_bytes(
    filename: str,
    raw_bytes: bytes,
    modality: str,
    *,
    is_synthetic: bool = False,
) -> ModalityVolume:
    """Load a NIfTI-1 file purely in memory and extract safe metadata.

    Free-text NIfTI header fields (descrip, aux_file, db_name, intent_name)
    are intentionally never read or returned to uphold privacy-by-design.
    """
    sha256 = compute_sha256(raw_bytes)
    img = _load_nifti_image_in_memory(filename, raw_bytes)

    raw_data = np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32)
    if raw_data.ndim == 4 and raw_data.shape[3] == 1:
        raw_data = raw_data[..., 0]
    if raw_data.ndim != 3:
        raise ValueError(
            f"Modality {modality} ('{filename}') must be a 3D volume, got shape {raw_data.shape}."
        )

    affine = np.asarray(img.affine, dtype=np.float64)
    if affine.shape != (4, 4) or not np.all(np.isfinite(affine)):
        raise ValueError(
            f"Modality {modality} ('{filename}') has an invalid or non-finite 4x4 affine matrix."
        )

    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    if len(zooms) != 3 or any(z <= 0 or not np.isfinite(z) for z in zooms):
        # Fallback to affine column norms if header zooms are corrupted/non-positive
        col_norms = tuple(float(np.linalg.norm(affine[:3, i])) for i in range(3))
        if any(z <= 0 or not np.isfinite(z) for z in col_norms):
            raise ValueError(
                f"Modality {modality} ('{filename}') has invalid voxel spacing: {zooms}."
            )
        zooms = col_norms

    try:
        axcodes_raw = nib.orientations.aff2axcodes(affine)
        axcodes = (
            str(axcodes_raw[0] or "?"),
            str(axcodes_raw[1] or "?"),
            str(axcodes_raw[2] or "?"),
        )
    except Exception:
        axcodes = ("?", "?", "?")

    dtype_str = str(img.get_data_dtype())
    shape = (int(raw_data.shape[0]), int(raw_data.shape[1]), int(raw_data.shape[2]))

    return ModalityVolume(
        modality=modality,
        filename=filename,
        sha256=sha256,
        data=raw_data,
        affine=affine,
        voxel_spacing=(zooms[0], zooms[1], zooms[2]),
        shape=shape,
        dtype=dtype_str,
        axcodes=axcodes,
        is_synthetic=is_synthetic,
    )


def check_modality_consistency(
    volumes: dict[str, ModalityVolume],
    *,
    affine_atol: float = 1e-3,
    affine_rtol: float = 1e-4,
) -> tuple[bool, list[str]]:
    """Verify all loaded modalities share identical 3D shape and affine matrix.

    Returns (is_consistent, list_of_error_messages).
    """
    if not volumes:
        return False, ["No MRI modalities were provided. Upload at least one modality."]

    ordered_keys = list(volumes.keys())
    ref_key = ordered_keys[0]
    ref = volumes[ref_key]
    errors: list[str] = []

    for mod in ordered_keys[1:]:
        cur = volumes[mod]
        if cur.shape != ref.shape:
            errors.append(
                f"Shape mismatch: {mod} has shape {cur.shape}, expected {ref.shape} (matching {ref_key})."
            )
        if not np.allclose(cur.affine, ref.affine, rtol=affine_rtol, atol=affine_atol):
            max_diff = float(np.max(np.abs(cur.affine - ref.affine)))
            errors.append(
                f"Affine mismatch: {mod} affine differs from {ref_key} by up to {max_diff:.4g} "
                f"(tolerance atol={affine_atol}). Spacing {mod}={tuple(round(s, 3) for s in cur.voxel_spacing)} mm "
                f"vs {ref_key}={tuple(round(s, 3) for s in ref.voxel_spacing)} mm."
            )

    return len(errors) == 0, errors


def export_mask_to_nifti_bytes(
    mask: np.ndarray,
    affine: np.ndarray,
    voxel_spacing: Iterable[float] | None = None,
) -> bytes:
    """Serialize a 3D segmentation mask to .nii.gz bytes preserving original affine.

    Clears free-text header fields to ensure zero patient identifiers in output.
    """
    mask_u8 = np.asarray(mask, dtype=np.uint8)
    affine_f64 = np.asarray(affine, dtype=np.float64)
    img = nib.Nifti1Image(mask_u8, affine_f64)
    img.set_sform(affine_f64, code=1)
    img.set_qform(affine_f64, code=1)
    img.header.set_xyzt_units(xyz="mm", t="sec")
    if voxel_spacing is not None:
        zooms = tuple(float(z) for z in voxel_spacing)[:3]
        if len(zooms) == 3 and all(z > 0 for z in zooms):
            img.header.set_zooms(zooms)
    # Explicitly blank text header fields
    img.header["descrip"] = b"NeuroScan QA Research Mask"
    img.header["aux_file"] = b""
    img.header["db_name"] = b""

    raw_nii = img.to_bytes()
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="wb", mtime=0) as gz:
        gz.write(raw_nii)
    return out.getvalue()
