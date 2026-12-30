"""Convert 2D MRI images (.jpg / .png) into synthetic 3D .nii.gz volumes for demo testing.

WARNING: DUMMY, FOR TESTING ONLY.
2D pictures (such as Kaggle classification .jpg/.png datasets) do not contain
3D spatial geometry or millimeter voxel spacing. This helper builds an
isotropic 1.0 mm synthetic 3D stack purely in memory so users can preview
display enhancement and pipeline mechanics. It must NEVER be treated as a
valid 3D clinical MRI scan.
"""

from __future__ import annotations

import gzip
import io

import cv2
import nibabel as nib
import numpy as np


def convert_2d_image_bytes_to_nifti_gz(
    raw_bytes: bytes,
    *,
    target_xy: int = 128,
    depth_slices: int = 64,
) -> bytes:
    """Decode a 2D .jpg/.png byte buffer and pack a synthetic 3D .nii.gz volume."""
    if not raw_bytes:
        raise ValueError("Uploaded 2D image is empty (0 bytes).")

    arr_1d = np.frombuffer(raw_bytes, dtype=np.uint8)
    gray = cv2.imdecode(arr_1d, cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.size == 0:
        raise ValueError("Could not decode file as a valid .jpg or .png image.")

    resized = cv2.resize(gray, (target_xy, target_xy), interpolation=cv2.INTER_AREA)
    # Pre-rotate -90 deg so extract_2d_slice (rot90 k=1) renders the photo upright
    oriented = np.rot90(resized, k=-1).astype(np.float32)

    # Zero out near-black borders typical of JPEG compression so non-zero masks behave cleanly
    oriented = np.where(oriented < 10.0, 0.0, oriented)

    vol = np.zeros((target_xy, target_xy, depth_slices), dtype=np.float32)
    center = (depth_slices - 1) / 2.0
    sigma_z = max(depth_slices / 3.5, 1.0)
    for z in range(depth_slices):
        weight = float(np.exp(-0.5 * ((z - center) / sigma_z) ** 2))
        if weight > 0.15:
            vol[:, :, z] = oriented * weight

    affine = np.eye(4, dtype=np.float64)
    affine[:3, 3] = [-target_xy / 2.0, -target_xy / 2.0, -depth_slices / 2.0]

    img = nib.Nifti1Image(vol, affine)
    img.set_sform(affine, code=1)
    img.set_qform(affine, code=1)
    img.header.set_xyzt_units(xyz="mm", t="sec")
    img.header["descrip"] = b"SYNTHETIC_2D_PHOTO_CONVERSION"

    raw_nii = img.to_bytes()
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="wb", mtime=0) as gz:
        gz.write(raw_nii)
    return out.getvalue()
