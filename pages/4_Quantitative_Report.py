"""Page 4: Quantitative Volumetric Summary & Exportable Reports."""

from __future__ import annotations

import json
import pandas as pd
import streamlit as st

from pipeline.audit import AuditLogger, utc_iso_timestamp
from pipeline.constants import (
    AI_SUGGESTION_LABEL,
    APP_NAME,
    REGION_NAMES,
    REGION_ORDER,
)
from pipeline.infer import InferenceResult
from pipeline.io import ModalityVolume, export_mask_to_nifti_bytes
from pipeline.postprocess import PostprocessResult
from pipeline.preprocess import PreprocessedBatch
from pipeline.qc import QCReport
from pipeline.report import generate_pdf_report
from ui_common import (
    render_persistent_header,
    render_results_provenance_and_warnings,
)

st.set_page_config(
    page_title=f"{APP_NAME} — Quantitative Report",
    page_icon="📊",
    layout="wide",
)

render_persistent_header("4. Quantitative Report & Exports")

audit: AuditLogger = st.session_state["audit_logger"]
volumes: dict[str, ModalityVolume] = st.session_state.get("volumes", {})
qc_report: QCReport | None = st.session_state.get("qc_report")
batch: PreprocessedBatch | None = st.session_state.get("preprocessed_batch")
infer_res: InferenceResult | None = st.session_state.get("infer_result")
post_res: PostprocessResult | None = st.session_state.get("postprocess_result")

if not volumes or qc_report is None or batch is None or infer_res is None or post_res is None:
    st.warning("Upload and run a scan on **`Consent and Upload`** before generating quantitative reports.")
    st.stop()

render_results_provenance_and_warnings()

st.subheader(f"Volumetric & Morphometric Summary ({AI_SUGGESTION_LABEL})")
st.caption("Volumes are computed directly from native voxel spacing (dx × dy × dz / 1000) in mL — never voxels alone.")

rows = []
for r in REGION_ORDER:
    rm = post_res.metrics[r]
    bbox_str = (
        f"{rm.bbox_extent_mm[0]:.1f} × {rm.bbox_extent_mm[1]:.1f} × {rm.bbox_extent_mm[2]:.1f} mm"
        if rm.bbox_extent_mm is not None
        else "None (0.000 mL)"
    )
    rows.append(
        {
            "Region": REGION_NAMES[r],
            "Volume (mL)": round(rm.volume_ml, 3),
            "Connected Components": rm.component_count,
            "Small Components Removed": rm.components_removed,
            "Bounding Box Extent (mm)": bbox_str,
            "Inference Time (ms)": round(infer_res.inference_time_ms, 1),
            "QC Gate Status": qc_report.overall_status
            + (" (Overridden)" if st.session_state.get("qc_override_used") else ""),
            "Reviewer Decision": st.session_state["reviewer_decisions"]["regions"].get(r, "Pending"),
        }
    )

st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Whole Tumor (WT)", f"{post_res.metrics['WT'].volume_ml:.3f} mL")
m2.metric("Tumor Core (TC)", f"{post_res.metrics['TC'].volume_ml:.3f} mL")
m3.metric("Enhancing Tumor (ET)", f"{post_res.metrics['ET'].volume_ml:.3f} mL")
m4.metric("Hierarchy Voxels Adjusted", f"{post_res.hierarchy_voxels_fixed}")

st.markdown("---")
st.subheader("Export Research Artifacts (No Patient Identifiers)")

ts_now = st.session_state.get("run_timestamp") or utc_iso_timestamp()
rev_decisions = st.session_state["reviewer_decisions"]

# Build structured JSON export
json_payload = {
    "disclaimer": "Research prototype, not a medical device",
    "ai_status": AI_SUGGESTION_LABEL,
    "is_synthetic_data": bool(st.session_state.get("is_synthetic_data", False)),
    "is_dummy_model": infer_res.is_dummy,
    "timestamp_utc": ts_now,
    "model": {
        "version": infer_res.model_version,
        "sha256": infer_res.model_hash,
        "runtime_version": infer_res.runtime_version,
        "threshold": infer_res.threshold,
        "tta_enabled": infer_res.tta_enabled,
        "tta_passes": infer_res.tta_passes,
        "inference_time_ms": round(infer_res.inference_time_ms, 2),
    },
    "inputs": {
        mod: {
            "sha256": vol.sha256,
            "shape": list(vol.shape),
            "voxel_spacing_mm": list(vol.voxel_spacing),
            "orientation": "".join(vol.axcodes),
            "dtype": vol.dtype,
        }
        for mod, vol in volumes.items()
    },
    "qc": {
        **qc_report.to_dict(),
        "override_used": bool(st.session_state.get("qc_override_used", False)),
    },
    "postprocessing": post_res.to_metrics_dict(),
    "reviewer_decisions": rev_decisions,
}
json_bytes = json.dumps(json_payload, indent=2).encode("utf-8")

# Build NIfTI-1 mask export preserving original affine
nifti_bytes = export_mask_to_nifti_bytes(
    post_res.combined_label_orig,
    batch.crop_meta.orig_affine,
    voxel_spacing=next(iter(volumes.values())).voxel_spacing,
)

c_pdf, c_nii, c_json, c_aud = st.columns(4)

with c_pdf:
    if st.button("📄 Generate PDF Report", type="primary", use_container_width=True):
        try:
            with st.spinner("Rendering PDF report in memory..."):
                pdf_bytes = generate_pdf_report(
                    timestamp_iso=ts_now,
                    volumes=volumes,
                    qc_report=qc_report,
                    qc_override_used=bool(st.session_state.get("qc_override_used", False)),
                    infer_result=infer_res,
                    postprocess_result=post_res,
                    ras_volumes=batch.ras_volumes,
                    reviewer_decisions=rev_decisions,
                    is_synthetic_data=bool(st.session_state.get("is_synthetic_data", False)),
                )
                st.session_state["pdf_bytes"] = pdf_bytes
                audit.log(
                    "generate_pdf_report",
                    file_hashes={m: v.sha256 for m, v in volumes.items()},
                    model_hash=infer_res.model_hash,
                )
        except Exception as exc:
            audit.log_exception("generate_pdf_report", exc)
            st.error(f"PDF generation failed: {exc}")

    if st.session_state.get("pdf_bytes") is not None:
        st.download_button(
            "⬇️ Download PDF Report",
            data=st.session_state["pdf_bytes"],
            file_name="neuroscan_qa_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

with c_nii:
    st.download_button(
        "🧠 Download Mask (.nii.gz)",
        data=nifti_bytes,
        file_name="neuroscan_qa_mask.nii.gz",
        mime="application/gzip",
        use_container_width=True,
        help="BraTS integer labels (0=BG, 1=NCR/NET, 2=ED, 4=ET) mapped back to original volume space & affine.",
    )

with c_json:
    st.download_button(
        "📋 Download Results (.json)",
        data=json_bytes,
        file_name="neuroscan_qa_results.json",
        mime="application/json",
        use_container_width=True,
    )

with c_aud:
    st.download_button(
        "🧾 Download Audit Log (.jsonl)",
        data=audit.to_jsonl(),
        file_name="neuroscan_qa_audit.jsonl",
        mime="application/x-ndjson",
        use_container_width=True,
    )
