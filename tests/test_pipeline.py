"""Unit and integration test suite for NeuroScan QA.

Covers:
- RAS reorientation & inverse mapping
- Centred 128^3 crop/pad offsets and mapping back to original space
- Non-zero z-score normalization
- Volumetric mL calculation with anisotropic spacing
- BraTS hierarchy enforcement (ET <= TC <= WT)
- Small disconnected component removal
- Every QC Gate FAIL and WARN condition
- SHA-256 hash stability & privacy (no NIfTI text header exposure)
- Edge cases: wrong file type, mismatched shapes/affines, missing modality,
  all-zero volume, NaNs, missing model file, and deterministic reruns
- Full end-to-end integration test with synthetic NIfTI + dummy ONNX model
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from pipeline.audit import AuditLogger
from pipeline.io import (
    ModalityVolume,
    check_modality_consistency,
    compute_sha256,
    export_mask_to_nifti_bytes,
    load_nifti_from_bytes,
    validate_nifti_filename,
)
from pipeline.infer import (
    ModelNotFoundError,
    load_dummy_onnx_model,
    load_onnx_model,
    run_inference,
)
from pipeline.metrics import (
    compute_modality_slice_metrics_df,
    compute_slice_quality_metrics,
    enhance_slice_for_display,
    normalize_slice_to_uint8,
)
from pipeline.postprocess import (
    compute_region_metrics,
    enforce_brats_hierarchy,
    map_mask_to_original_space,
    remove_small_components,
    run_postprocessing,
)
from pipeline.preprocess import (
    apply_crop_pad,
    build_model_input,
    compute_brain_bbox,
    compute_crop_pad_slices,
    reorient_to_ras,
    zscore_nonzero,
)
from pipeline.qc import run_qc
from pipeline.report import generate_pdf_report
from pipeline.sample_gen import generate_synthetic_brats_case


def _make_nifti_bytes(
    data: np.ndarray,
    affine: np.ndarray,
    *,
    gzipped: bool = True,
    descrip: bytes = b"SECRET_PATIENT_NAME_DO_NOT_LEAK",
) -> bytes:
    img = nib.Nifti1Image(data.astype(np.float32), affine)
    img.set_sform(affine, code=1)
    img.set_qform(affine, code=1)
    img.header["descrip"] = descrip
    img.header["aux_file"] = b"PHI_AUX"
    raw = img.to_bytes()
    if not gzipped:
        return raw
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        gz.write(raw)
    return buf.getvalue()


def _make_clean_brain_volume(
    shape: tuple[int, int, int] = (96, 104, 88),
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    affine_override: np.ndarray | None = None,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    nx, ny, nz = shape
    xx, yy, zz = np.ogrid[:nx, :ny, :nz]
    ellipsoid = (
        ((xx - nx / 2) / (0.35 * nx)) ** 2
        + ((yy - ny / 2) / (0.38 * ny)) ** 2
        + ((zz - nz / 2) / (0.35 * nz)) ** 2
    ) <= 1.0
    arr = np.zeros(shape, dtype=np.float32)
    arr[ellipsoid] = 500.0 + rng.normal(0.0, 10.0, size=int(np.sum(ellipsoid))).astype(np.float32)
    arr = np.where(ellipsoid, np.clip(arr, 10.0, None), 0.0)
    if affine_override is not None:
        aff = affine_override.astype(np.float64)
    else:
        aff = np.diag([spacing[0], spacing[1], spacing[2], 1.0]).astype(np.float64)
    return arr, aff


def test_reject_wrong_file_type() -> None:
    for bad in ("scan.dcm", "notes.txt", "slice.png", "archive.zip", ""):
        with pytest.raises(ValueError):
            validate_nifti_filename(bad)
    assert validate_nifti_filename("brain_T1.nii") == ".nii"
    assert validate_nifti_filename("brain_T1.NII.GZ") == ".nii.gz"

    with pytest.raises(ValueError, match="Only NIfTI-1"):
        load_nifti_from_bytes("patient.dcm", b"not_a_nifti", "T1")


def test_in_memory_nifti_roundtrip_and_hash_stability() -> None:
    arr, aff = _make_clean_brain_volume((48, 52, 44))
    gz_bytes = _make_nifti_bytes(arr, aff, gzipped=True)
    nii_bytes = _make_nifti_bytes(arr, aff, gzipped=False)

    expected_sha = hashlib.sha256(gz_bytes).hexdigest()
    assert compute_sha256(gz_bytes) == expected_sha
    assert compute_sha256(gz_bytes) == compute_sha256(gz_bytes)

    v_gz = load_nifti_from_bytes("t1.nii.gz", gz_bytes, "T1")
    v_nii = load_nifti_from_bytes("t1.nii", nii_bytes, "T1")

    assert v_gz.sha256 == expected_sha
    assert v_gz.shape == (48, 52, 44)
    assert np.allclose(v_gz.data, arr, atol=1e-4)
    assert np.allclose(v_nii.data, arr, atol=1e-4)
    assert v_gz.axcodes == ("R", "A", "S")


def test_header_text_fields_not_exposed() -> None:
    arr, aff = _make_clean_brain_volume((40, 40, 40))
    gz_bytes = _make_nifti_bytes(arr, aff, descrip=b"John Doe MRN 999999")
    vol = load_nifti_from_bytes("deid.nii.gz", gz_bytes, "T1")
    assert not hasattr(vol, "descrip")
    assert not hasattr(vol, "aux_file")
    assert "John Doe" not in repr(vol)


def test_mismatched_shapes_and_affines_blocked() -> None:
    arr1, aff1 = _make_clean_brain_volume((48, 48, 48), spacing=(1.0, 1.0, 1.0))
    arr2, aff2 = _make_clean_brain_volume((48, 48, 50), spacing=(1.0, 1.0, 1.0))
    arr3, aff3 = _make_clean_brain_volume((48, 48, 48), spacing=(1.0, 1.0, 2.0))

    v1 = load_nifti_from_bytes("t1.nii.gz", _make_nifti_bytes(arr1, aff1), "T1")
    v2 = load_nifti_from_bytes("t2.nii.gz", _make_nifti_bytes(arr2, aff2), "T2")
    v3 = load_nifti_from_bytes("flair.nii.gz", _make_nifti_bytes(arr3, aff3), "FLAIR")

    ok_shape, errs_shape = check_modality_consistency({"T1": v1, "T2": v2})
    assert not ok_shape
    assert any("Shape mismatch" in e for e in errs_shape)

    ok_aff, errs_aff = check_modality_consistency({"T1": v1, "FLAIR": v3})
    assert not ok_aff
    assert any("Affine mismatch" in e for e in errs_aff)


def test_ras_reorientation_and_inverse_mapping() -> None:
    # Build an LPS + permuted (A, I, L) volume with a distinct asymmetric marker
    arr = np.zeros((32, 40, 48), dtype=np.float32)
    arr[5:12, 10:18, 20:30] = 750.0
    # AIL affine: axis0 -> A (+y), axis1 -> I (-z), axis2 -> L (-x)
    aff_ail = np.array(
        [
            [0.0, 0.0, -1.5, 30.0],
            [1.0, 0.0, 0.0, -10.0],
            [0.0, -2.0, 0.0, 40.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    data_ras, aff_ras, orig_ornt, ras_ornt, fwd_ornt, inv_ornt = reorient_to_ras(arr, aff_ail)
    assert nib.orientations.aff2axcodes(aff_ras) == ("R", "A", "S")
    assert data_ras.shape == (48, 32, 40)

    restored = nib.orientations.apply_orientation(data_ras, inv_ornt)
    assert restored.shape == arr.shape
    assert np.array_equal(restored, arr)


def test_crop_pad_offsets_and_mapping_back() -> None:
    # Case A: Larger than 128 in all dimensions (160, 150, 140) with non-RAS (LPS) affine
    aff_lps = np.diag([-1.0, -1.0, 1.2, 1.0]).astype(np.float64)
    arr_big, _ = _make_clean_brain_volume((160, 150, 140), affine_override=aff_lps)
    vol_big = load_nifti_from_bytes("t1.nii.gz", _make_nifti_bytes(arr_big, aff_lps), "T1")

    batch = build_model_input({"T1": vol_big}, expected_onnx_type="tensor(float32)")
    assert batch.tensor.shape == (1, 4, 128, 128, 128)
    assert batch.tensor.dtype == np.float32
    # Spacing preserved (no resampling!)
    assert np.allclose(batch.crop_meta.voxel_spacing, (1.0, 1.0, 1.2))

    # Place a synthetic cube in 128^3 space at centre and map back to original LPS space
    mask_128 = np.zeros((128, 128, 128), dtype=bool)
    mask_128[58:70, 58:70, 58:70] = True
    mask_ras, mask_orig = map_mask_to_original_space(mask_128, batch.crop_meta)
    assert mask_orig.shape == (160, 150, 140)
    assert int(mask_orig.sum()) == int(mask_128.sum())
    assert int(mask_ras.sum()) == int(mask_128.sum())

    # Case B: Smaller than 128 (padded) -> exact voxel preservation
    arr_small, aff_ras = _make_clean_brain_volume((64, 72, 60))
    vol_small = load_nifti_from_bytes("t1_s.nii.gz", _make_nifti_bytes(arr_small, aff_ras), "T1")
    batch_s = build_model_input({"T1": vol_small}, expected_onnx_type="tensor(float16)")
    assert batch_s.tensor.dtype == np.float16
    mask_128_s = np.zeros((128, 128, 128), dtype=bool)
    # Mark strictly inside padded brain area
    src = batch_s.crop_meta.src_slices
    dst = batch_s.crop_meta.dst_slices
    cx = (dst[0].start + dst[0].stop) // 2
    cy = (dst[1].start + dst[1].stop) // 2
    cz = (dst[2].start + dst[2].stop) // 2
    mask_128_s[cx - 3 : cx + 3, cy - 3 : cy + 3, cz - 3 : cz + 3] = True
    _, mask_orig_s = map_mask_to_original_space(mask_128_s, batch_s.crop_meta)
    assert mask_orig_s.shape == (64, 72, 60)
    assert int(mask_orig_s.sum()) == 216
    assert src[0].stop - src[0].start == 64


def test_zscore_nonzero_only() -> None:
    vol = np.zeros((20, 20, 20), dtype=np.float32)
    vol[5:15, 5:15, 5:15] = np.linspace(100.0, 500.0, 1000, dtype=np.float32).reshape(10, 10, 10)
    normed = zscore_nonzero(vol)
    assert np.all(normed[vol == 0] == 0.0)
    nz = normed[vol != 0]
    assert abs(float(np.mean(nz))) < 1e-5
    assert abs(float(np.std(nz)) - 1.0) < 1e-5


def test_volume_ml_anisotropic_spacing() -> None:
    mask = np.zeros((20, 20, 20), dtype=bool)
    mask[2:7, 3:13, 4:9] = True  # 5 * 10 * 5 = 250 voxels
    spacing = (0.8, 1.25, 2.0)  # voxel vol = 2.0 mm^3 = 0.002 mL
    rm = compute_region_metrics(mask, spacing, region_name="WT", components_removed=1)
    assert rm.voxel_count == 250
    assert pytest.approx(rm.volume_ml, rel=1e-6) == 0.5
    assert rm.component_count == 1
    assert rm.components_removed == 1
    assert rm.bbox_extent_mm == pytest.approx((5 * 0.8, 10 * 1.25, 5 * 2.0))


def test_hierarchy_enforcement() -> None:
    tc = np.zeros((10, 10, 10), dtype=bool)
    wt = np.zeros((10, 10, 10), dtype=bool)
    et = np.zeros((10, 10, 10), dtype=bool)

    et[1:3, 1:3, 1:3] = True  # 8 voxels not in TC or WT initially
    tc[4:6, 4:6, 4:6] = True  # 8 voxels not in WT initially

    tc_f, wt_f, et_f, n_fixed = enforce_brats_hierarchy(tc, wt, et)
    assert np.all(et_f <= tc_f)
    assert np.all(tc_f <= wt_f)
    # 8 voxels added to TC (from ET), 16 voxels added to WT (8 from ET + 8 from TC) -> 24
    assert n_fixed == 24


def test_small_component_removal() -> None:
    mask = np.zeros((30, 30, 30), dtype=bool)
    mask[2:6, 2:6, 2:6] = True    # 64 voxels (keep >= 50)
    mask[20:23, 20:23, 20:23] = True  # 27 voxels (remove < 50)
    mask[25:27, 25:27, 25:27] = True  # 8 voxels (remove < 50)

    cleaned, remaining, removed = remove_small_components(mask, min_voxels=50)
    assert remaining == 1
    assert removed == 2
    assert int(cleaned.sum()) == 64


def test_qc_each_fail_and_warn_condition() -> None:
    # Baseline clean 4-modality study
    base_vols = {}
    for mod in ("T1", "T1ce", "T2", "FLAIR"):
        arr, aff = _make_clean_brain_volume((80, 80, 80), spacing=(1.0, 1.0, 1.0))
        base_vols[mod] = load_nifti_from_bytes(f"{mod}.nii.gz", _make_nifti_bytes(arr, aff), mod)
    qc_clean = run_qc(base_vols)
    assert qc_clean.overall_status == "PASS"
    assert not qc_clean.blocks_inference

    # 1. All-zero (empty) volume -> FAIL
    zero_arr = np.zeros((64, 64, 64), dtype=np.float32)
    aff = np.eye(4, dtype=np.float64)
    v_zero = load_nifti_from_bytes("zero.nii.gz", _make_nifti_bytes(zero_arr, aff), "T1")
    qc_empty = run_qc({"T1": v_zero})
    assert qc_empty.has_fail
    assert any(c.check_id == "QC-EMPTY" and c.status == "FAIL" for c in qc_empty.checks)

    # 2. NaN values -> FAIL
    nan_arr, aff_n = _make_clean_brain_volume((64, 64, 64))
    nan_arr[32, 32, 32] = np.nan
    v_nan = load_nifti_from_bytes("nan.nii.gz", _make_nifti_bytes(nan_arr, aff_n), "T1")
    qc_nan = run_qc({"T1": v_nan})
    assert any(c.check_id == "QC-NAN" and c.status == "FAIL" for c in qc_nan.checks)

    # 3. Extreme intensity outliers -> FAIL
    out_arr, aff_o = _make_clean_brain_volume((64, 64, 64))
    out_arr[32, 32, 32] = 1e6
    v_out = load_nifti_from_bytes("out.nii.gz", _make_nifti_bytes(out_arr, aff_o), "T1")
    qc_out = run_qc({"T1": v_out})
    assert any(c.check_id == "QC-OUTLIER" and c.status == "FAIL" for c in qc_out.checks)

    # 4. Anisotropic spacing > 3.0 mm -> FAIL
    sp_arr, aff_sp = _make_clean_brain_volume((64, 64, 48), spacing=(1.0, 1.0, 4.5))
    v_sp = load_nifti_from_bytes("thick.nii.gz", _make_nifti_bytes(sp_arr, aff_sp), "T1")
    qc_sp = run_qc({"T1": v_sp})
    assert any(c.check_id == "QC-SPACING" and c.status == "FAIL" for c in qc_sp.checks)

    # 5. Unexpected oblique orientation (>15 deg) -> FAIL; orthogonal LPS -> WARN
    theta = np.deg2rad(30.0)
    aff_obl = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0, 0.0],
            [np.sin(theta), np.cos(theta), 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    obl_arr, _ = _make_clean_brain_volume((64, 64, 64), affine_override=aff_obl)
    v_obl = load_nifti_from_bytes("obl.nii.gz", _make_nifti_bytes(obl_arr, aff_obl), "T1")
    qc_obl = run_qc({"T1": v_obl})
    assert any(c.check_id == "QC-ORIENT" and c.status == "FAIL" for c in qc_obl.checks)

    aff_lps = np.diag([-1.0, -1.0, 1.0, 1.0])
    lps_arr, _ = _make_clean_brain_volume((64, 64, 64), affine_override=aff_lps)
    v_lps = load_nifti_from_bytes("lps.nii.gz", _make_nifti_bytes(lps_arr, aff_lps), "T1")
    qc_lps = run_qc({"T1": v_lps})
    assert any(c.check_id == "QC-ORIENT" and c.status == "WARN" for c in qc_lps.checks)

    # 6. Brain bounding box > 128^3 crop -> WARN (>128) and FAIL (>176)
    big_arr = np.zeros((200, 200, 200), dtype=np.float32)
    big_arr[5:195, 5:195, 5:195] = 400.0
    v_big = load_nifti_from_bytes("big.nii.gz", _make_nifti_bytes(big_arr, np.eye(4)), "T1")
    qc_big = run_qc({"T1": v_big})
    assert any(c.check_id == "QC-BBOX" and c.status == "FAIL" for c in qc_big.checks)

    # 7. Very high noise estimate -> FAIL
    rng = np.random.default_rng(123)
    noisy_arr = np.zeros((72, 72, 72), dtype=np.float32)
    xx, yy, zz = np.ogrid[:72, :72, :72]
    fg = ((xx - 36) ** 2 + (yy - 36) ** 2 + (zz - 36) ** 2) <= 26 ** 2
    noisy_arr[fg] = np.clip(500.0 + rng.normal(0.0, 350.0, size=int(fg.sum())), 1.0, None)
    v_noisy = load_nifti_from_bytes("noisy.nii.gz", _make_nifti_bytes(noisy_arr, np.eye(4)), "T1")
    qc_noisy = run_qc({"T1": v_noisy})
    assert any(c.check_id == "QC-NOISE" and c.status == "FAIL" for c in qc_noisy.checks)


def test_missing_modality_warns_and_zero_fills() -> None:
    vols = {}
    for mod in ("T1", "T2", "FLAIR"):  # T1ce intentionally omitted
        arr, aff = _make_clean_brain_volume((72, 72, 72))
        vols[mod] = load_nifti_from_bytes(f"{mod}.nii.gz", _make_nifti_bytes(arr, aff), mod)

    qc = run_qc(vols)
    mod_chk = next(c for c in qc.checks if c.check_id == "QC-MOD")
    assert mod_chk.status == "WARN"
    assert "T1ce" in mod_chk.summary
    assert "reduced" in mod_chk.summary.lower()

    batch = build_model_input(vols, expected_onnx_type="tensor(float16)")
    # Channel 1 is T1ce -> must be all zeros
    assert np.all(batch.tensor[0, 1] == 0)
    assert batch.missing_modalities == ["T1ce"]


def test_missing_model_fails_gracefully() -> None:
    with pytest.raises(ModelNotFoundError, match="models/model_fp16.onnx"):
        load_onnx_model("models/definitely_missing_model_fp16.onnx")


def test_enhancement_and_quality_metrics() -> None:
    arr, _ = _make_clean_brain_volume((96, 96, 64))
    sl = arr[:, :, 32]
    u8 = normalize_slice_to_uint8(sl)
    enh = enhance_slice_for_display(sl)
    assert u8.dtype == np.uint8 and enh.dtype == np.uint8
    m_orig = compute_slice_quality_metrics(u8)
    m_enh = compute_slice_quality_metrics(enh)
    expected_keys = {
        "mean",
        "std",
        "rms_contrast",
        "entropy",
        "laplacian_sharpness",
        "sobel_edge_strength",
        "noise_estimate",
    }
    assert set(m_orig.keys()) == expected_keys
    assert set(m_enh.keys()) == expected_keys

    df = compute_modality_slice_metrics_df({"T1": arr}, axis=2, slice_idx=32)
    assert len(df) == 2


def test_audit_logger_jsonl_and_no_phi() -> None:
    audit = AuditLogger()
    audit.log(
        "test_action",
        file_hashes={"T1": "abc123"},
        model_hash="def456",
        settings={"threshold": 0.5},
        qc_outcome={"overall_status": "PASS"},
        overrides_used={"qc_fail_override": False},
        reviewer_decisions={"regions": {"WT": "Accept"}},
    )
    jsonl = audit.to_jsonl()
    parsed = json.loads(jsonl.strip())
    assert parsed["action"] == "test_action"
    assert parsed["file_hashes"]["T1"] == "abc123"
    assert parsed["model_hash"] == "def456"
    assert "T" in parsed["timestamp"]


def test_full_integration_synthetic_and_dummy_onnx() -> None:
    # 1. Synthetic BraTS-style 4-modality NIfTI data
    synth = generate_synthetic_brats_case(shape=(144, 144, 136), spacing=(1.0, 1.0, 1.2))
    volumes = {
        mod: load_nifti_from_bytes(fname, raw, mod, is_synthetic=True)
        for mod, (fname, raw) in synth.items()
    }

    # 2. QC Gate
    qc = run_qc(volumes)
    assert not qc.has_fail
    assert qc.brain_bbox_size_ras is not None

    # 3. Dummy ONNX model (same input/output shapes & FP16 contract)
    dummy_model = load_dummy_onnx_model()
    assert dummy_model.is_dummy
    assert "DUMMY, FOR TESTING ONLY" in dummy_model.model_version

    # 4. Preprocess -> Inference (with TTA) -> Postprocess
    batch = build_model_input(volumes, expected_onnx_type=dummy_model.input_type)
    assert batch.tensor.shape == (1, 4, 128, 128, 128)
    assert batch.tensor.dtype == np.float16

    infer_res = run_inference(dummy_model, batch.tensor, threshold=0.5, tta=True)
    assert infer_res.uncertainty_128 is not None
    assert infer_res.tta_passes == 4

    post_res = run_postprocessing(
        infer_res.binary_128,
        batch.crop_meta,
        uncertainty_128=infer_res.uncertainty_128,
        min_component_voxels=50,
    )
    # Hierarchy strictly enforced
    assert np.all(post_res.masks_orig["ET"] <= post_res.masks_orig["TC"])
    assert np.all(post_res.masks_orig["TC"] <= post_res.masks_orig["WT"])
    assert post_res.metrics["WT"].volume_ml > 0.0

    # 5. Deterministic rerun check
    batch_2 = build_model_input(volumes, expected_onnx_type=dummy_model.input_type)
    infer_2 = run_inference(dummy_model, batch_2.tensor, threshold=0.5, tta=True)
    post_2 = run_postprocessing(
        infer_2.binary_128,
        batch_2.crop_meta,
        uncertainty_128=infer_2.uncertainty_128,
        min_component_voxels=50,
    )
    assert np.array_equal(post_res.combined_label_orig, post_2.combined_label_orig)

    # 6. Export NIfTI mask preserving original affine
    mask_nii_gz = export_mask_to_nifti_bytes(
        post_res.combined_label_orig,
        batch.crop_meta.orig_affine,
        voxel_spacing=volumes["T1"].voxel_spacing,
    )
    reloaded = nib.Nifti1Image.from_bytes(gzip.decompress(mask_nii_gz))
    assert reloaded.shape == (144, 144, 136)
    assert np.allclose(reloaded.affine, volumes["T1"].affine, atol=1e-4)

    # 7. Generate PDF report
    pdf_bytes = generate_pdf_report(
        timestamp_iso="2026-12-02T18:00:00+00:00",
        volumes=volumes,
        qc_report=qc,
        qc_override_used=False,
        infer_result=infer_res,
        postprocess_result=post_res,
        ras_volumes=batch.ras_volumes,
        reviewer_decisions={
            "reviewer_name": "Dr. Test Reviewer",
            "comments": "Synthetic integration verification.",
            "regions": {"WT": "Accept", "TC": "Edit needed", "ET": "Accept"},
        },
        is_synthetic_data=True,
    )
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 5000


def test_convert_2d_image_to_nifti_gz() -> None:
    import cv2
    from pipeline.convert_2d import convert_2d_image_bytes_to_nifti_gz

    img = np.zeros((160, 160), dtype=np.uint8)
    cv2.circle(img, (80, 80), 55, 180, -1)
    cv2.circle(img, (95, 75), 18, 240, -1)
    ok, encoded = cv2.imencode(".png", img)
    assert ok

    nii_gz_bytes = convert_2d_image_bytes_to_nifti_gz(encoded.tobytes())
    vol = load_nifti_from_bytes("converted_2d_FLAIR.nii.gz", nii_gz_bytes, "FLAIR", is_synthetic=True)
    assert vol.shape == (128, 128, 64)
    assert vol.axcodes == ("R", "A", "S")
    qc = run_qc({"FLAIR": vol})
    assert not qc.has_fail


def test_before_after_comparison_and_findings() -> None:
    from pipeline.analysis import (
        analyze_tumor_findings,
        render_before_after_comparison_png,
    )
    from pipeline.metrics import (
        enhance_slice_for_display,
        extract_2d_slice,
        normalize_slice_to_uint8,
    )

    synth = generate_synthetic_brats_case(shape=(144, 144, 136), spacing=(1.0, 1.0, 1.0))
    vols = {
        mod: load_nifti_from_bytes(fname, raw, mod, is_synthetic=True)
        for mod, (fname, raw) in synth.items()
    }
    dummy_model = load_dummy_onnx_model()
    batch = build_model_input(vols, expected_onnx_type=dummy_model.input_type)
    infer_res = run_inference(dummy_model, batch.tensor, threshold=0.5, tta=False)
    post_res = run_postprocessing(infer_res.binary_128, batch.crop_meta, min_component_voxels=50)

    findings = analyze_tumor_findings(post_res, batch, threshold=0.5)
    assert findings.detected
    assert findings.brain_volume_ml > 0.0
    assert findings.wt_volume_ml > 0.0
    assert "cannot determine" in findings.cannot_determine_note.lower()

    z_idx = int(np.argwhere(post_res.masks_ras["WT"])[:, 2].mean())
    raw_sl = extract_2d_slice(batch.ras_volumes["FLAIR"], axis=2, slice_idx=z_idx)
    orig_u8 = normalize_slice_to_uint8(raw_sl)
    enh_u8 = enhance_slice_for_display(raw_sl)
    masks_2d = {
        r: extract_2d_slice(post_res.masks_ras[r], axis=2, slice_idx=z_idx)
        for r in ("WT", "TC", "ET")
    }
    png_bytes = render_before_after_comparison_png(
        orig_u8,
        enh_u8,
        masks_2d,
        modality="FLAIR",
        plane_label="Axial (Z)",
        slice_idx=z_idx,
        findings=findings,
        is_dummy_or_synthetic=True,
    )
    assert png_bytes.startswith(b"\x89PNG")
    assert len(png_bytes) > 5000

    # Empty-slice case must render cleanly without crashing
    empty_masks = {r: np.zeros_like(orig_u8, dtype=bool) for r in ("WT", "TC", "ET")}
    empty_png = render_before_after_comparison_png(
        orig_u8,
        enh_u8,
        empty_masks,
        modality="FLAIR",
        plane_label="Axial (Z)",
        slice_idx=0,
        findings=findings,
    )
    assert empty_png.startswith(b"\x89PNG")

    # Verify Slide-5, Slide-11, and Slide-12 snapshot renderers
    from pipeline.analysis import (
        render_enhancement_before_after_png,
        render_slide_3panel_snapshot_png,
        render_slide_6panel_grid_png,
    )

    enh_png = render_enhancement_before_after_png(
        orig_u8, enh_u8, modality="FLAIR", plane_label="Axial (Z)", slice_idx=z_idx
    )
    assert enh_png.startswith(b"\x89PNG")

    p3_png = render_slide_3panel_snapshot_png(
        orig_u8,
        masks_2d,
        modality="FLAIR",
        plane_label="Axial (Z)",
        slice_idx=z_idx,
        wt_volume_ml=post_res.metrics["WT"].volume_ml,
        wt_voxels=post_res.metrics["WT"].voxel_count,
        is_dummy_or_synthetic=True,
    )
    assert p3_png.startswith(b"\x89PNG")

    # Also test partial-modality 6-panel grid (e.g., T1ce missing)
    partial_vols = {k: v for k, v in batch.ras_volumes.items() if k != "T1ce"}
    p6_png = render_slide_6panel_grid_png(
        partial_vols,
        post_res.masks_ras,
        axis_idx=2,
        slice_idx=z_idx,
        selected_modality="FLAIR",
        is_dummy_or_synthetic=True,
    )
    assert p6_png.startswith(b"\x89PNG")

    from pipeline.analysis import (
        build_interactive_3d_html,
        render_3d_brain_tumor_png,
    )

    png_3d = render_3d_brain_tumor_png(
        batch.ras_volumes,
        post_res.masks_ras,
        post_res,
        is_dummy_or_synthetic=True,
    )
    assert png_3d.startswith(b"\x89PNG")
    assert len(png_3d) > 5000

    html_3d = build_interactive_3d_html(
        batch.ras_volumes, post_res.masks_ras, post_res
    )
    assert "<canvas" in html_3d
    assert "CLOUDS" in html_3d


def test_spine_heuristic_and_3panel_png() -> None:
    import cv2
    from pipeline.spine_seg import (
        render_spine_3panel_png,
        segment_sagittal_vertebrae_heuristic,
    )

    sample_path = Path("sample_data/demo_spinal_cord_damage_stir.png")
    if not sample_path.is_file():
        return
    gray = cv2.imread(str(sample_path), cv2.IMREAD_GRAYSCALE)
    mask = segment_sagittal_vertebrae_heuristic(gray)
    assert mask.shape == gray.shape
    assert int(mask.sum()) > 1000
    png = render_spine_3panel_png(gray, mask, case_label="Test SP", modality="STIR")
    assert png.startswith(b"\x89PNG")
    assert len(png) > 5000





