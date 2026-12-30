"""Page 3: Streamlined 3-Option Dashboard after Tumor Identification."""

from __future__ import annotations

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from pipeline.analysis import (
    analyze_tumor_findings,
    build_interactive_3d_html,
    render_3d_brain_tumor_png,
    render_enhancement_before_after_png,
    render_slide_3panel_snapshot_png,
    render_slide_6panel_grid_png,
)
from pipeline.constants import (
    AI_SUGGESTION_LABEL,
    APP_NAME,
    REGION_ORDER,
)
from pipeline.metrics import (
    enhance_slice_for_display,
    extract_2d_slice,
    normalize_slice_to_uint8,
)
from pipeline.postprocess import PostprocessResult
from pipeline.preprocess import PreprocessedBatch
from ui_common import (
    render_persistent_header,
    render_results_provenance_and_warnings,
)

st.set_page_config(
    page_title=f"{APP_NAME} — Results Dashboard",
    page_icon="🔬",
    layout="wide",
)

render_persistent_header("3. Tumor Identification Dashboard")

batch: PreprocessedBatch | None = st.session_state.get("preprocessed_batch")
post_res: PostprocessResult | None = st.session_state.get("postprocess_result")
infer_res = st.session_state.get("infer_result")

if batch is None or post_res is None or infer_res is None:
    st.warning("No segmentation results available yet. Complete **`Consent and Upload`** first (it auto-runs segmentation).")
    st.stop()

render_results_provenance_and_warnings()

# Compact slice & modality selector bar
c1, c2, c3 = st.columns([1.2, 1.2, 2.6])
with c1:
    display_mod = st.selectbox(
        "Modality",
        options=batch.present_modalities,
        index=batch.present_modalities.index("FLAIR")
        if "FLAIR" in batch.present_modalities
        else 0,
    )
with c2:
    axis_label = st.selectbox("Plane", options=["Axial (Z)", "Coronal (Y)", "Sagittal (X)"])
    axis_idx = {"Axial (Z)": 2, "Coronal (Y)": 1, "Sagittal (X)": 0}[axis_label]

vol_ras = batch.ras_volumes[display_mod]
max_slice = vol_ras.shape[axis_idx] - 1
default_slice = max_slice // 2
wt_ras = post_res.masks_ras.get("WT")
if wt_ras is not None and np.any(wt_ras):
    default_slice = int(np.clip(round(np.argwhere(wt_ras)[:, axis_idx].mean()), 0, max_slice))

with c3:
    slice_idx = st.slider(
        f"Slice Index ({axis_label})",
        min_value=0,
        max_value=max_slice,
        value=default_slice,
        key=f"dash_slice_{axis_idx}",
    )

# Prepare slice & findings once
raw_sl = extract_2d_slice(vol_ras, axis=axis_idx, slice_idx=slice_idx)
orig_u8 = normalize_slice_to_uint8(raw_sl)
enh_u8 = enhance_slice_for_display(raw_sl)
masks_2d = {
    r: extract_2d_slice(post_res.masks_ras[r], axis=axis_idx, slice_idx=slice_idx)
    for r in REGION_ORDER
}
is_dummy_or_synth = bool(infer_res.is_dummy) or bool(st.session_state.get("is_synthetic_data", False))
findings = analyze_tumor_findings(post_res, batch, threshold=float(infer_res.threshold))
wt_m = post_res.metrics["WT"]
tc_m = post_res.metrics["TC"]
et_m = post_res.metrics["ET"]

# ==============================================================================
# EXACTLY 3 CLEAN DASHBOARD OPTIONS
# ==============================================================================
opt_snap, opt_enh, opt_3d = st.tabs(
    [
        "1️⃣ Tumor Segmentation Snapshot",
        "2️⃣ Before & After Enhancement",
        "3️⃣ 3D Brain & Tumor Picture",
    ]
)

# OPTION 1 (Default): Tumor Segmentation Snapshot (Slide 11 & Slide 12 style + Cream Cards)
with opt_snap:
    st.markdown(
        f'<div class="ns-eyebrow-gold">STAGE 4 RESULT SNAPSHOT</div>'
        f'<div class="ns-stage-title">Segmentation Output — {display_mod} ({axis_label} #{slice_idx})</div>',
        unsafe_allow_html=True,
    )
    view_mode = st.radio(
        "Snapshot View",
        options=["3-Panel Output (Original | Overlay | Mask)", "6-Panel Multi-Modality Grid (2×3)"],
        horizontal=True,
    )
    if view_mode.startswith("3-Panel"):
        snap_png = render_slide_3panel_snapshot_png(
            orig_u8,
            masks_2d,
            modality=display_mod,
            plane_label=axis_label,
            slice_idx=slice_idx,
            wt_volume_ml=wt_m.volume_ml,
            wt_voxels=wt_m.voxel_count,
            is_dummy_or_synthetic=is_dummy_or_synth,
        )
        dl_name = f"neuroscan_3panel_{display_mod}_slice{slice_idx}.png"
    else:
        snap_png = render_slide_6panel_grid_png(
            batch.ras_volumes,
            post_res.masks_ras,
            axis_idx=axis_idx,
            slice_idx=slice_idx,
            selected_modality=display_mod,
            is_dummy_or_synthetic=is_dummy_or_synth,
        )
        dl_name = f"neuroscan_6panel_{display_mod}_slice{slice_idx}.png"

    st.image(
        snap_png,
        caption=f"{view_mode} — {AI_SUGGESTION_LABEL}.",
        use_container_width=True,
    )

    mod_desc_map = {
        "FLAIR": "FLAIR (High-Contrast Whole Tumor)",
        "T1ce": "T1ce (Contrast-Enhanced Active Rim)",
        "T1": "T1 (Baseline Anatomy / Core)",
        "T2": "T2 (Fluid & Edema Sensitivity)",
    }
    p1, p2, p3 = st.columns(3)
    with p1:
        st.markdown(
            f'<div class="ns-cream-card"><b>Modality:</b> {mod_desc_map.get(display_mod, display_mod)}</div>',
            unsafe_allow_html=True,
        )
    with p2:
        st.markdown(
            f'<div class="ns-cream-card"><b>ROI:</b> WT {wt_m.volume_ml:.2f} · TC {tc_m.volume_ml:.2f} · ET {et_m.volume_ml:.2f} mL</div>',
            unsafe_allow_html=True,
        )
    with p3:
        st.markdown(
            f'<div class="ns-cream-card"><b>Location (RAS est.):</b> {findings.hemisphere_location}</div>',
            unsafe_allow_html=True,
        )

    st.caption(
        f"**Non-diagnostic note:** {findings.status_headline} Exact medical cause, grade, or "
        "benign vs. malignant status cannot be determined from MRI segmentation alone — review by a qualified radiologist is required."
    )
    st.download_button(
        "⬇️ Download Segmentation Snapshot (.png)",
        data=snap_png,
        file_name=dl_name,
        mime="image/png",
    )

# OPTION 2: Before & After Enhancement (Slide 5 style)
with opt_enh:
    st.markdown(
        '<div class="ns-eyebrow-teal">STAGE 2–3 RESULT SNAPSHOT</div>'
        '<div class="ns-stage-title">Before vs After Enhancement (Display Only)</div>',
        unsafe_allow_html=True,
    )
    enh_ba_png = render_enhancement_before_after_png(
        orig_u8,
        enh_u8,
        modality=display_mod,
        plane_label=axis_label,
        slice_idx=slice_idx,
    )
    st.image(
        enh_ba_png,
        caption=f"BEFORE (Raw {display_mod}) vs AFTER (CLAHE + Denoise) — display only; never fed to model.",
        use_container_width=True,
    )
    st.download_button(
        "⬇️ Download Before / After Enhancement (.png)",
        data=enh_ba_png,
        file_name=f"neuroscan_enhancement_{display_mod}_slice{slice_idx}.png",
        mime="image/png",
    )

# OPTION 3: Interactive 3D Brain & Tumor View + 3-Angle PNG
with opt_3d:
    st.markdown(
        '<div class="ns-eyebrow-gold">3D RECONSTRUCTION</div>'
        '<div class="ns-stage-title">Interactive 3D Brain &amp; Tumor Picture</div>',
        unsafe_allow_html=True,
    )
    html_3d = build_interactive_3d_html(batch.ras_volumes, post_res.masks_ras, post_res)
    components.html(html_3d, height=495, scrolling=False)

    png_3d = render_3d_brain_tumor_png(
        batch.ras_volumes,
        post_res.masks_ras,
        post_res,
        is_dummy_or_synthetic=is_dummy_or_synth,
    )
    st.image(
        png_3d,
        caption=f"3-angle 3D surface reconstruction (Isometric, Top, Front) — {AI_SUGGESTION_LABEL}.",
        use_container_width=True,
    )
    st.download_button(
        "⬇️ Download 3D Brain & Tumor Picture (.png)",
        data=png_3d,
        file_name=f"neuroscan_3d_tumor_{display_mod}.png",
        mime="image/png",
    )
