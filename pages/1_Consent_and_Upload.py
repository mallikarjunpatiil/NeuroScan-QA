"""Page 1: Privacy Consent, Single Unified Upload & Instant Stage 4 Result Snapshot."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import streamlit as st

from pipeline.analysis import (
    render_enhancement_before_after_png,
    render_slide_3panel_snapshot_png,
)
from pipeline.audit import AuditLogger, utc_iso_timestamp
from pipeline.constants import (
    AI_SUGGESTION_LABEL,
    APP_NAME,
    DEFAULT_MIN_COMPONENT_VOXELS,
    DEFAULT_THRESHOLD,
    DUMMY_LABEL,
    MODALITIES,
    REGION_ORDER,
)
from pipeline.convert_2d import convert_2d_image_bytes_to_nifti_gz
from pipeline.infer import run_inference
from pipeline.io import (
    ModalityVolume,
    check_modality_consistency,
    load_nifti_from_bytes,
)
from pipeline.metrics import (
    compute_slice_quality_metrics,
    enhance_slice_for_display,
    extract_2d_slice,
    normalize_slice_to_uint8,
)
from pipeline.postprocess import run_postprocessing
from pipeline.preprocess import build_model_input
from pipeline.qc import run_qc
from pipeline.sample_gen import generate_synthetic_brats_case
from pipeline.spine_seg import (
    render_spine_3panel_png,
    segment_sagittal_vertebrae_heuristic,
)
from ui_common import get_active_model, render_persistent_header

st.set_page_config(
    page_title=f"{APP_NAME} — Upload & Segment",
    page_icon="📥",
    layout="wide",
)

render_persistent_header("1. Privacy Consent & MRI Upload")

audit: AuditLogger = st.session_state["audit_logger"]

st.info(
    "**Privacy & Data Protection Notice (HIPAA Safe Harbor & India DPDP Act 2023 Mindset):** "
    "Data is processed strictly **in memory** and never saved to disk. Do **not** upload files containing "
    "patient identifiers; free-text NIfTI headers are ignored and only SHA-256 hashes + geometry are logged."
)

consent = st.checkbox(
    "I confirm that any uploaded MRI data is de-identified, intended strictly for research/educational "
    "demonstration, and I consent to in-memory processing for this session.",
    value=bool(st.session_state.get("consent_given", False)),
    key="consent_checkbox",
)
st.session_state["consent_given"] = consent

if not consent:
    st.warning("Please tick the consent checkbox above to unlock upload.")
    st.stop()


def _reset_downstream_state() -> None:
    st.session_state["qc_report"] = None
    st.session_state["qc_override_used"] = False
    st.session_state["preprocessed_batch"] = None
    st.session_state["infer_result"] = None
    st.session_state["postprocess_result"] = None
    st.session_state["run_timestamp"] = None
    st.session_state["pdf_bytes"] = None
    st.session_state["spine_result"] = None
    st.session_state["reviewer_decisions"] = {
        "reviewer_name": "",
        "comments": "",
        "regions": {r: "Pending" for r in REGION_ORDER},
    }


def _detect_modality_from_name(filename: str, used: set[str]) -> str:
    """Auto-detect BraTS modality from filename (checking t1ce/t1c before t1)."""
    low = filename.lower()
    if "flair" in low and "FLAIR" not in used:
        return "FLAIR"
    if ("t1ce" in low or "t1gd" in low or "t1c" in low) and "T1ce" not in used:
        return "T1ce"
    if "t2" in low and "T2" not in used:
        return "T2"
    if "t1" in low and "T1" not in used:
        return "T1"
    for fallback in ("FLAIR", "T1", "T1ce", "T2"):
        if fallback not in used:
            return fallback
    return "FLAIR"


def _run_silent_qc_and_segment(volumes: dict[str, ModalityVolume], *, allow_override: bool = False) -> None:
    """Run QC checks silently in background, then execute ONNX segmentation."""
    consistent, geo_errors = check_modality_consistency(volumes)
    if not consistent:
        st.error(
            "🛑 **Modality geometry mismatch:** All uploaded scans must share the same shape and affine.\n\n"
            + "\n".join(f"- {e}" for e in geo_errors)
        )
        return

    qc_report = run_qc(volumes)
    st.session_state["qc_report"] = qc_report
    audit.log(
        "auto_qc_check",
        file_hashes={m: v.sha256 for m, v in volumes.items()},
        qc_outcome=qc_report.to_dict(),
    )

    if qc_report.has_fail and not allow_override:
        fail_msgs = [f"**{c.name}**: {c.summary}" for c in qc_report.checks if c.status == "FAIL"]
        st.error(
            "🛑 **Input quality issue detected (segmentation paused):**\n\n"
            + "\n".join(f"- {m}" for m in fail_msgs)
        )
        return

    loaded_model, model_err = get_active_model()
    if model_err or loaded_model is None:
        st.warning(model_err or "No ONNX model available.")
        return

    threshold = float(st.session_state.get("threshold", DEFAULT_THRESHOLD))
    min_comp = int(st.session_state.get("min_component_voxels", DEFAULT_MIN_COMPONENT_VOXELS))

    with st.spinner("Running AI segmentation (SegResNet ONNX)…"):
        batch = build_model_input(volumes, expected_onnx_type=loaded_model.input_type)
        infer_res = run_inference(loaded_model, batch.tensor, threshold=threshold, tta=False)
        post_res = run_postprocessing(
            infer_res.binary_128,
            batch.crop_meta,
            uncertainty_128=infer_res.uncertainty_128,
            min_component_voxels=min_comp,
        )
        st.session_state["preprocessed_batch"] = batch
        st.session_state["infer_result"] = infer_res
        st.session_state["postprocess_result"] = post_res
        st.session_state["run_timestamp"] = utc_iso_timestamp()
        st.session_state["pdf_bytes"] = None
        audit.log(
            "run_inference",
            file_hashes={m: v.sha256 for m, v in volumes.items()},
            model_hash=infer_res.model_hash,
            settings={
                "model_version": infer_res.model_version,
                "threshold": infer_res.threshold,
                "min_component_voxels": min_comp,
            },
            qc_outcome={"overall_status": qc_report.overall_status},
            overrides_used={"qc_fail_override": bool(allow_override and qc_report.has_fail)},
        )


st.markdown(
    '<div class="ns-eyebrow-teal">SINGLE UNIFIED UPLOAD</div>'
    '<div class="ns-stage-title">Upload MRI Scan(s) — Auto-Segments in ~2.3 s</div>',
    unsafe_allow_html=True,
)
st.caption(
    "Drop **1 to 4 NIfTI files** (`*_t1`, `*_t1ce`, `*_t2`, `*_flair` — auto-detected) "
    "**or a single 2D MRI photo** (`.jpg`/`.png`, converted in memory as `DUMMY, FOR TESTING ONLY`). "
    "Quality checks run silently in the background."
)

uploaded_list = st.file_uploader(
    "Select MRI file(s)",
    type=None,
    accept_multiple_files=True,
    key="unified_mri_uploader",
)

b1, b2, b3 = st.columns([1.4, 1.5, 1.0])
with b1:
    load_clicked = st.button("🚀 Upload & Run Segmentation", type="primary", use_container_width=True)
with b2:
    sample_clicked = st.button(f"🧪 Load Sample & Run ({DUMMY_LABEL})", use_container_width=True)
with b3:
    clear_clicked = st.button("🗑️ Clear Session", use_container_width=True)

if clear_clicked:
    st.session_state["volumes"] = {}
    st.session_state["is_synthetic_data"] = False
    _reset_downstream_state()
    audit.log("clear_session_data")
    st.info("Session cleared.")

if sample_clicked:
    try:
        sample_dir = Path("sample_data")
        loaded_vols: dict[str, ModalityVolume] = {}
        sample_files = {mod: sample_dir / f"sample_synthetic_{mod}.nii.gz" for mod in MODALITIES}
        if all(p.is_file() for p in sample_files.values()):
            for mod, p in sample_files.items():
                loaded_vols[mod] = load_nifti_from_bytes(p.name, p.read_bytes(), mod, is_synthetic=True)
        else:
            for mod, (fname, raw) in generate_synthetic_brats_case().items():
                loaded_vols[mod] = load_nifti_from_bytes(fname, raw, mod, is_synthetic=True)

        st.session_state["volumes"] = loaded_vols
        st.session_state["is_synthetic_data"] = True
        _reset_downstream_state()
        audit.log(
            "load_sample_case",
            file_hashes={m: v.sha256 for m, v in loaded_vols.items()},
            settings={"is_synthetic": True},
        )
        _run_silent_qc_and_segment(loaded_vols)
    except Exception as exc:
        audit.log_exception("load_sample_case", exc)
        st.error(f"Could not run sample case: {exc}")

if load_clicked:
    if not uploaded_list:
        st.error("Please choose at least one `.nii`, `.nii.gz`, `.jpg`, or `.png` file first.")
    else:
        # Auto-route sagittal spine photos (e.g., *spine*, *spinal*, *stir*) to Spine CV demo helper
        first_uf = uploaded_list[0]
        first_low = first_uf.name.lower()
        is_spine_photo = (
            len(uploaded_list) == 1
            and first_low.endswith((".jpg", ".jpeg", ".png"))
            and any(tok in first_low for tok in ("spine", "spinal", "stir", "lumbar", "verteb"))
        )
        if is_spine_photo:
            try:
                raw_bytes = first_uf.getvalue()
                arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                gray_u8 = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
                if gray_u8 is None or gray_u8.size == 0:
                    raise ValueError("Could not decode spine image.")
                if max(gray_u8.shape) > 640:
                    scale = 512.0 / max(gray_u8.shape)
                    gray_u8 = cv2.resize(
                        gray_u8,
                        (int(gray_u8.shape[1] * scale), int(gray_u8.shape[0] * scale)),
                        interpolation=cv2.INTER_AREA,
                    )
                mask_2d = segment_sagittal_vertebrae_heuristic(gray_u8)
                spine_png = render_spine_3panel_png(
                    gray_u8, mask_2d, case_label="Uploaded Spine Scan", modality="STIR"
                )
                enh_spine_u8 = enhance_slice_for_display(gray_u8)
                spine_enh_png = render_enhancement_before_after_png(
                    gray_u8,
                    enh_spine_u8,
                    modality="STIR",
                    plane_label="Sagittal",
                    slice_idx=0,
                )
                _reset_downstream_state()
                st.session_state["spine_result"] = {
                    "png": spine_png,
                    "enh_png": spine_enh_png,
                    "metrics_before": compute_slice_quality_metrics(gray_u8),
                    "metrics_after": compute_slice_quality_metrics(enh_spine_u8),
                    "pixels": int(mask_2d.sum()),
                    "modality": "STIR (Short Tau Inversion Recovery)",
                    "filename": first_uf.name,
                }
                audit.log("run_spine_heuristic_demo", settings={"filename": first_uf.name, "pixels": int(mask_2d.sum())})
            except Exception as exc:
                audit.log_exception("run_spine_heuristic_demo", exc)
                st.error(f"Could not process spine image: {exc}")
        else:
            parsed_vols: dict[str, ModalityVolume] = {}
            load_errors: list[str] = []
            used_mods: set[str] = set()
            any_synthetic = False

            for uf in uploaded_list:
                fname = uf.name
                low = fname.lower()
                try:
                    raw_bytes = uf.getvalue()
                    if low.endswith((".jpg", ".jpeg", ".png")):
                        mod = _detect_modality_from_name(fname, used_mods)
                        used_mods.add(mod)
                        nii_gz_bytes = convert_2d_image_bytes_to_nifti_gz(raw_bytes)
                        parsed_vols[mod] = load_nifti_from_bytes(
                            f"converted_2d_{mod}.nii.gz", nii_gz_bytes, mod, is_synthetic=True
                        )
                        any_synthetic = True
                    else:
                        mod = _detect_modality_from_name(fname, used_mods)
                        used_mods.add(mod)
                        parsed_vols[mod] = load_nifti_from_bytes(fname, raw_bytes, mod, is_synthetic=False)
                except Exception as exc:
                    load_errors.append(f"**{fname}**: {exc}")
                    audit.log_exception("upload_parse_error", exc)

            if load_errors:
                for err in load_errors:
                    st.error(err)
            elif parsed_vols:
                st.session_state["volumes"] = parsed_vols
                st.session_state["is_synthetic_data"] = any_synthetic
                _reset_downstream_state()
                audit.log(
                    "upload_modalities",
                    file_hashes={m: v.sha256 for m, v in parsed_vols.items()},
                    settings={"is_synthetic": any_synthetic},
                )
                _run_silent_qc_and_segment(parsed_vols)

# Allow explicit research override only if silent background QC caught a FAIL
qc_rep = st.session_state.get("qc_report")
if qc_rep is not None and qc_rep.has_fail and st.session_state.get("postprocess_result") is None:
    if st.checkbox("I understand the input quality risk and want to proceed for research purposes"):
        st.session_state["qc_override_used"] = True
        _run_silent_qc_and_segment(st.session_state["volumes"], allow_override=True)

# Render Spine 3-panel snapshot if a spine MRI photo was uploaded
spine_res = st.session_state.get("spine_result")
if spine_res is not None:
    st.markdown("---")
    st.markdown(
        '<div class="ns-eyebrow-gold">STAGE 4 RESULT SNAPSHOT</div>'
        '<div class="ns-stage-title">Spine Segmentation Output — Vertebral Bodies (STIR · Demo Heuristic)</div>',
        unsafe_allow_html=True,
    )
    st.image(
        spine_res["png"],
        caption=(
            "Classical CV heuristic (CSF-canal anchoring + disc/endplate separation) — "
            "DEMO ONLY, not a trained 3D U-Net (skaliy/spine-segmentation)."
        ),
        use_container_width=True,
    )
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown(
            f'<div class="ns-cream-card"><b>Modality:</b> {spine_res["modality"]}</div>',
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            '<div class="ns-cream-card"><b>ROI:</b> Vertebral spine segmentation (CV demo)</div>',
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            f'<div class="ns-cream-card"><b>Segmented area:</b> {spine_res["pixels"]:,} pixels</div>',
            unsafe_allow_html=True,
        )
    st.markdown("")
    st.download_button(
        "⬇️ Download Spine 3-Panel Snapshot (.png)",
        data=spine_res["png"],
        file_name="neuroscan_spine_3panel.png",
        mime="image/png",
        type="primary",
    )

    if "enh_png" in spine_res:
        st.markdown("---")
        st.markdown(
            '<div class="ns-eyebrow-teal">STAGE 2–3 RESULT SNAPSHOT</div>'
            '<div class="ns-stage-title">Image Quality Improvement &amp; Noise Reduction (STIR)</div>',
            unsafe_allow_html=True,
        )
        st.image(
            spine_res["enh_png"],
            caption="BEFORE (Raw STIR) vs AFTER (Non-Local Means Denoising + CLAHE Contrast Enhancement).",
            use_container_width=True,
        )
        mb = spine_res["metrics_before"]
        ma = spine_res["metrics_after"]
        q1, q2, q3, q4, q5 = st.columns(5)
        q1.metric("Noise Estimate ↓", f"{ma['noise_estimate']:.2f}", f"{ma['noise_estimate'] - mb['noise_estimate']:+.2f}", delta_color="inverse")
        q2.metric("RMS Contrast", f"{ma['rms_contrast']:.1f}", f"{ma['rms_contrast'] - mb['rms_contrast']:+.1f}")
        q3.metric("Sharpness", f"{ma['laplacian_sharpness']:.1f}", f"{ma['laplacian_sharpness'] - mb['laplacian_sharpness']:+.1f}")
        q4.metric("Entropy", f"{ma['entropy']:.2f}", f"{ma['entropy'] - mb['entropy']:+.2f}")
        q5.metric("Edge Strength", f"{ma['sobel_edge_strength']:.1f}", f"{ma['sobel_edge_strength'] - mb['sobel_edge_strength']:+.1f}")
        st.download_button(
            "⬇️ Download Before / After Enhancement (.png)",
            data=spine_res["enh_png"],
            file_name="neuroscan_spine_enhancement.png",
            mime="image/png",
        )

# ==============================================================================
# INSTANT STAGE 4 RESULT SNAPSHOT (exact Slide-11 style!)
# ==============================================================================
batch = st.session_state.get("preprocessed_batch")
post_res = st.session_state.get("postprocess_result")
infer_res = st.session_state.get("infer_result")

if batch is not None and post_res is not None and infer_res is not None:
    st.markdown("---")
    display_mod = next(
        (m for m in ("FLAIR", "T1ce", "T2", "T1") if m in batch.present_modalities),
        batch.present_modalities[0],
    )
    vol_ras = batch.ras_volumes[display_mod]
    wt_ras = post_res.masks_ras["WT"]
    z_idx = int(np.clip(round(np.argwhere(wt_ras)[:, 2].mean()), 0, vol_ras.shape[2] - 1)) if np.any(wt_ras) else vol_ras.shape[2] // 2

    raw_sl = extract_2d_slice(vol_ras, axis=2, slice_idx=z_idx)
    orig_u8 = normalize_slice_to_uint8(raw_sl)
    masks_2d = {r: extract_2d_slice(post_res.masks_ras[r], axis=2, slice_idx=z_idx) for r in REGION_ORDER}
    wt_m = post_res.metrics["WT"]
    tc_m = post_res.metrics["TC"]
    et_m = post_res.metrics["ET"]
    is_dummy_or_synth = bool(infer_res.is_dummy) or bool(st.session_state.get("is_synthetic_data", False))

    st.markdown(
        f'<div class="ns-eyebrow-gold">STAGE 4 RESULT SNAPSHOT</div>'
        f'<div class="ns-stage-title">Real Segmentation Output — Brain MRI ({display_mod})</div>',
        unsafe_allow_html=True,
    )

    snap_png = render_slide_3panel_snapshot_png(
        orig_u8,
        masks_2d,
        modality=display_mod,
        plane_label="Axial (Z)",
        slice_idx=z_idx,
        wt_volume_ml=wt_m.volume_ml,
        wt_voxels=wt_m.voxel_count,
        is_dummy_or_synthetic=is_dummy_or_synth,
    )
    st.image(
        snap_png,
        caption=f"Original MRI | Red Tumor Overlay | Binary Mask ({AI_SUGGESTION_LABEL}) — {infer_res.inference_time_ms:.0f} ms CPU.",
        use_container_width=True,
    )

    mod_desc_map = {
        "FLAIR": "FLAIR (Fluid-Attenuated Inversion Recovery)",
        "T1ce": "T1ce (Contrast-Enhanced T1)",
        "T1": "T1 (Baseline Anatomy)",
        "T2": "T2 (Fluid / Edema Sensitivity)",
    }
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f'<div class="ns-cream-card"><b>Modality:</b> {mod_desc_map.get(display_mod, display_mod)}</div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="ns-cream-card"><b>ROI:</b> Tumor segmentation (TC {tc_m.volume_ml:.2f} · ET {et_m.volume_ml:.2f} mL)</div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="ns-cream-card"><b>Segmented volume:</b> {wt_m.volume_ml:.2f} mL ({wt_m.voxel_count:,} voxels)</div>',
            unsafe_allow_html=True,
        )

    st.markdown("")
    st.download_button(
        "⬇️ Download 3-Panel Result Snapshot (.png)",
        data=snap_png,
        file_name=f"neuroscan_result_{display_mod}.png",
        mime="image/png",
        type="primary",
    )

    st.markdown("---")
    st.markdown(
        f'<div class="ns-eyebrow-teal">STAGE 2–3 RESULT SNAPSHOT</div>'
        f'<div class="ns-stage-title">Image Quality Improvement &amp; Noise Reduction ({display_mod})</div>',
        unsafe_allow_html=True,
    )
    enh_u8 = enhance_slice_for_display(raw_sl)
    enh_ba_png = render_enhancement_before_after_png(
        orig_u8,
        enh_u8,
        modality=display_mod,
        plane_label="Axial (Z)",
        slice_idx=z_idx,
    )
    st.image(
        enh_ba_png,
        caption=f"BEFORE (Raw {display_mod}) vs AFTER (Non-Local Means Denoising + CLAHE — display only; never fed to model).",
        use_container_width=True,
    )
    mb = compute_slice_quality_metrics(orig_u8)
    ma = compute_slice_quality_metrics(enh_u8)
    q1, q2, q3, q4, q5 = st.columns(5)
    q1.metric("Noise Estimate ↓", f"{ma['noise_estimate']:.2f}", f"{ma['noise_estimate'] - mb['noise_estimate']:+.2f}", delta_color="inverse")
    q2.metric("RMS Contrast", f"{ma['rms_contrast']:.1f}", f"{ma['rms_contrast'] - mb['rms_contrast']:+.1f}")
    q3.metric("Sharpness", f"{ma['laplacian_sharpness']:.1f}", f"{ma['laplacian_sharpness'] - mb['laplacian_sharpness']:+.1f}")
    q4.metric("Entropy", f"{ma['entropy']:.2f}", f"{ma['entropy'] - mb['entropy']:+.2f}")
    q5.metric("Edge Strength", f"{ma['sobel_edge_strength']:.1f}", f"{ma['sobel_edge_strength'] - mb['sobel_edge_strength']:+.1f}")
    st.download_button(
        "⬇️ Download Before / After Enhancement (.png)",
        data=enh_ba_png,
        file_name=f"neuroscan_enhancement_{display_mod}.png",
        mime="image/png",
    )
    st.caption(
        "Open **`Segmentation Review`** for the full 3-option dashboard (Snapshot, Enhancement, 3D View), "
        "**`3D Image`** for the 360° viewer, or **`Quantitative Report`** to download PDF / `.nii.gz` mask."
    )
