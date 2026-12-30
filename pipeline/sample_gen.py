"""Synthetic BraTS-style NIfTI volume generator (DUMMY, FOR TESTING ONLY).

Produces realistic-looking multi-parametric 3D MRI phantoms (T1, T1ce, T2, FLAIR)
with an ellipsoidal brain, synthetic tumor core, peritumoral edema, and
enhancing rim so end-to-end QA, preprocessing, and dummy inference can be
demonstrated without patient data.
"""

from __future__ import annotations

import gzip
import io
import nibabel as nib
import numpy as np


def generate_synthetic_brats_case(
    *,
    shape: tuple[int, int, int] = (144, 144, 136),
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    seed: int = 42,
) -> dict[str, tuple[str, bytes]]:
    """Generate 4 synthetic .nii.gz modality files in memory.

    Returns dict mapping modality -> (filename, gzipped_nifti_bytes).
    All generated data is purely synthetic (DUMMY, FOR TESTING ONLY).
    """
    rng = np.random.default_rng(seed)
    nx, ny, nz = shape
    cx, cy, cz = nx / 2.0, ny / 2.0, nz / 2.0

    xx, yy, zz = np.ogrid[:nx, :ny, :nz]
    brain_norm = (
        ((xx - cx) / (0.36 * nx)) ** 2
        + ((yy - cy) / (0.42 * ny)) ** 2
        + ((zz - cz) / (0.38 * nz)) ** 2
    )
    brain_mask = brain_norm <= 1.0
    wm_mask = brain_norm <= 0.72
    ventricle_mask = (
        (((xx - cx) / (0.08 * nx)) ** 2
         + ((yy - cy) / (0.14 * ny)) ** 2
         + ((zz - cz) / (0.10 * nz)) ** 2) <= 1.0
    )

    # Synthetic lesion off-center in right frontal/parietal region
    tx, ty, tz = cx + 16.0, cy + 10.0, cz + 6.0
    r_wt = np.sqrt(((xx - tx) / 14.0) ** 2 + ((yy - ty) / 12.0) ** 2 + ((zz - tz) / 11.0) ** 2)
    r_tc = np.sqrt(((xx - tx) / 8.5) ** 2 + ((yy - ty) / 7.5) ** 2 + ((zz - tz) / 7.0) ** 2)
    wt_mask = (r_wt <= 1.0) & brain_mask
    tc_mask = (r_tc <= 1.0) & brain_mask
    et_mask = (r_tc <= 0.95) & (r_tc >= 0.45) & brain_mask

    # Modality-specific intensity profiles (BraTS-like contrast)
    profiles = {
        "T1": {"gm": 420.0, "wm": 560.0, "csf": 160.0, "wt": 340.0, "tc": 260.0, "et": 330.0},
        "T1ce": {"gm": 430.0, "wm": 570.0, "csf": 165.0, "wt": 360.0, "tc": 280.0, "et": 920.0},
        "T2": {"gm": 480.0, "wm": 340.0, "csf": 880.0, "wt": 820.0, "tc": 740.0, "et": 650.0},
        "FLAIR": {"gm": 440.0, "wm": 370.0, "csf": 120.0, "wt": 900.0, "tc": 680.0, "et": 600.0},
    }

    affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0]).astype(np.float64)
    affine[:3, 3] = [-cx * spacing[0], -cy * spacing[1], -cz * spacing[2]]

    out: dict[str, tuple[str, bytes]] = {}
    for mod, p in profiles.items():
        vol = np.zeros(shape, dtype=np.float32)
        vol[brain_mask] = p["gm"]
        vol[wm_mask] = p["wm"]
        vol[ventricle_mask] = p["csf"]
        vol[wt_mask] = p["wt"]
        vol[tc_mask] = p["tc"]
        vol[et_mask] = p["et"]

        noise = rng.normal(0.0, 14.0, size=shape).astype(np.float32)
        vol = np.where(brain_mask, np.clip(vol + noise, 1.0, None), 0.0)

        img = nib.Nifti1Image(vol, affine)
        img.set_sform(affine, code=1)
        img.set_qform(affine, code=1)
        img.header.set_xyzt_units(xyz="mm", t="sec")
        img.header["descrip"] = b"SYNTHETIC_DUMMY_SAMPLE"
        raw_nii = img.to_bytes()
        bio = io.BytesIO()
        with gzip.GzipFile(fileobj=bio, mode="wb", mtime=0) as gz:
            gz.write(raw_nii)
        out[mod] = (f"sample_synthetic_{mod}.nii.gz", bio.getvalue())

    return out
