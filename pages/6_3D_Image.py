"""Page 6: Dedicated Interactive 3D Brain & Tumor Image Viewer."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from pipeline.analysis import (
    build_interactive_3d_html,
    render_3d_brain_tumor_png,
)
from pipeline.audit import AuditLogger
from pipeline.constants import AI_SUGGESTION_LABEL, APP_NAME, DUMMY_LABEL, MODALITIES
from pipeline.io import ModalityVolume, load_nifti_from_bytes
from pipeline.postprocess import PostprocessResult, RegionMetrics
from pipeline.preprocess import PreprocessedBatch, reorient_to_ras
from pipeline.sample_gen import generate_synthetic_brats_case
from ui_common import (
    render_persistent_header,
    render_results_provenance_and_warnings,
)

st.set_page_config(
    page_title=f"{APP_NAME} — 3D Image",
    page_icon="🧊",
    layout="wide",
)

render_persistent_header("3D Brain & Tumor Image")

audit: AuditLogger = st.session_state["audit_logger"]
batch: PreprocessedBatch | None = st.session_state.get("preprocessed_batch")
post_res: PostprocessResult | None = st.session_state.get("postprocess_result")
infer_res = st.session_state.get("infer_result")
volumes: dict[str, ModalityVolume] = st.session_state.get("volumes", {})

# Case 1: Full segmentation already done -> Interactive 3D Brain + Tumor
if batch is not None and post_res is not None and infer_res is not None:
    render_results_provenance_and_warnings()
    is_dummy_or_synth = bool(infer_res.is_dummy) or bool(st.session_state.get("is_synthetic_data", False))

    st.markdown(
        '<div class="ns-eyebrow-gold">INTERACTIVE 3D RECONSTRUCTION</div>'
        '<div class="ns-stage-title">360° Brain &amp; Tumor Surface View</div>',
        unsafe_allow_html=True,
    )

    k1, k2, k3 = st.columns(3)
    k1.metric("Whole Tumor (WT)", f"{post_res.metrics['WT'].volume_ml:.2f} mL")
    k2.metric("Tumor Core (TC)", f"{post_res.metrics['TC'].volume_ml:.2f} mL")
    k3.metric("Enhancing Tumor (ET)", f"{post_res.metrics['ET'].volume_ml:.2f} mL")

    html_3d = build_interactive_3d_html(batch.ras_volumes, post_res.masks_ras, post_res)
    components.html(html_3d, height=500, scrolling=False)

    png_3d = render_3d_brain_tumor_png(
        batch.ras_volumes,
        post_res.masks_ras,
        post_res,
        is_dummy_or_synthetic=is_dummy_or_synth,
    )
    st.image(
        png_3d,
        caption=f"3-angle 3D reconstruction (Isometric, Top, Front) — {AI_SUGGESTION_LABEL}.",
        use_container_width=True,
    )
    st.download_button(
        "⬇️ Download 3D Brain & Tumor Image (.png)",
        data=png_3d,
        file_name="neuroscan_3d_brain_tumor.png",
        mime="image/png",
        type="primary",
    )
    st.stop()

# Case 2: Volumes uploaded, before segmentation -> show 3D Brain Shell
if volumes:
    st.info(
        "Showing the **3D Brain Shell** from your loaded scan. "
        "Click **`Upload & Run Segmentation`** on **`Consent and Upload`** to overlay **WT / TC / ET** tumor regions in 3D."
    )
    ras_vols = {m: reorient_to_ras(v.data, v.affine)[0] for m, v in volumes.items()}
    ref_vol = next(iter(volumes.values()))
    empty_shape = next(iter(ras_vols.values())).shape
    empty_mask = np.zeros(empty_shape, dtype=bool)
    empty_masks = {"WT": empty_mask, "TC": empty_mask, "ET": empty_mask}
    empty_metrics = {
        r: RegionMetrics(r, 0.0, 0, 0, 0, None, None) for r in ("WT", "TC", "ET")
    }
    shell_post = PostprocessResult(
        masks_128={},
        masks_ras=empty_masks,
        masks_orig={},
        combined_label_orig=np.zeros(ref_vol.shape, dtype=np.uint8),
        uncertainty_ras=None,
        metrics=empty_metrics,
        hierarchy_voxels_fixed=0,
        min_component_voxels=50,
        voxel_spacing_mm=ref_vol.voxel_spacing,
    )

    html_3d = build_interactive_3d_html(ras_vols, empty_masks, shell_post)
    components.html(html_3d, height=500, scrolling=False)

    png_3d = render_3d_brain_tumor_png(
        ras_vols,
        empty_masks,
        shell_post,
        is_dummy_or_synthetic=bool(st.session_state.get("is_synthetic_data", False)),
    )
    st.image(png_3d, caption="3D brain shell preview (run QC Gate for tumor overlay).", use_container_width=True)
    st.download_button(
        "⬇️ Download 3D Brain Preview (.png)",
        data=png_3d,
        file_name="neuroscan_3d_brain_preview.png",
        mime="image/png",
    )
    st.stop()

# Case 3: Nothing loaded yet -> offer 1-click sample preview right here
st.warning("No MRI scan loaded yet. Upload a scan on **`Consent and Upload`**, or load the sample case below to preview in 3D.")
if st.button(f"🧪 Load Sample Case for 3D Preview ({DUMMY_LABEL})", type="primary"):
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
        st.session_state["consent_given"] = True
        st.session_state["volumes"] = loaded_vols
        st.session_state["is_synthetic_data"] = True
        st.session_state["qc_report"] = None
        audit.log(
            "load_sample_from_3d_page",
            file_hashes={m: v.sha256 for m, v in loaded_vols.items()},
            settings={"is_synthetic": True},
        )
        st.rerun()
    except Exception as exc:
        audit.log_exception("load_sample_from_3d_page", exc)
        st.error(f"Could not load sample case: {exc}")
