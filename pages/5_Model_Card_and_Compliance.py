"""Page 5: Model Card, Risk Register, Traceability & Standards Alignment."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import streamlit as st

from pipeline.constants import APP_NAME
from ui_common import render_persistent_header

st.set_page_config(
    page_title=f"{APP_NAME} — Model Card & Compliance",
    page_icon="📜",
    layout="wide",
)

render_persistent_header("5. Model Card, Risk Register & Standards Alignment")

st.info(
    "**Honest Alignment Statement:** NeuroScan QA is a research prototype designed to **align with** "
    "recognised medical-software and medical-AI engineering practices. It does **not** claim regulatory "
    "clearance, certification, or clinical validity."
)

tab_mc, tab_risk, tab_req, tab_std = st.tabs(
    [
        "Model Card (GMLP / CLAIM)",
        "Risk Register (ISO 14971)",
        "Requirements Traceability (IEC 62304)",
        "Standards Alignment Matrix",
    ]
)

with tab_mc:
    mc_path = Path("docs/model_card.md")
    if mc_path.is_file():
        st.markdown(mc_path.read_text(encoding="utf-8"))
    else:
        st.error("`docs/model_card.md` is missing.")

with tab_risk:
    risk_path = Path("docs/risk_register.md")
    if risk_path.is_file():
        st.markdown(risk_path.read_text(encoding="utf-8"))
    else:
        st.error("`docs/risk_register.md` is missing.")

with tab_req:
    req_path = Path("docs/requirements_traceability.md")
    if req_path.is_file():
        st.markdown(req_path.read_text(encoding="utf-8"))
    else:
        st.error("`docs/requirements_traceability.md` is missing.")

with tab_std:
    st.subheader("Standards Alignment (Honest Engineering Assessment)")
    alignment_rows = [
        {
            "Standard / Framework": "IEC 62304 (Software Lifecycle)",
            "How the Design Reflects It": (
                "Modular pipeline architecture (io, qc, preprocess, infer, postprocess, metrics, report, audit), "
                "requirements traceability table in docs/requirements_traceability.md, pinned dependencies, "
                "versioned releases, and automated pytest unit + integration tests."
            ),
            "What Is NOT Done (Gaps vs. Full Compliance)": (
                "No formal Software Safety Classification sign-off, no certified Quality Management System (ISO 13485), "
                "no independent SOUP verification audit, and no formal release change-control board."
            ),
        },
        {
            "Standard / Framework": "ISO 14971 (Risk Management)",
            "How the Design Reflects It": (
                "Documented risk register covering missed tumor, false detection, wrong orientation, missing modality, "
                "corrupted file, OOD input, and automation bias; pre-inference QC gate with FAIL block/override; "
                "hierarchy enforcement; TTA uncertainty map; explicit warning banners."
            ),
            "What Is NOT Done (Gaps vs. Full Compliance)": (
                "No formal clinical Risk Management File (RMF) signed by medical/regulatory leads, no quantitative "
                "residual risk acceptability sign-off, and no post-market surveillance loop."
            ),
        },
        {
            "Standard / Framework": "FDA GMLP & CLAIM",
            "How the Design Reflects It": (
                "Transparent Model Card reporting BraTS 2020 split (295/18/56), test Dice scores marked as "
                "pretrained/not re-validated here, known failure modes, small local benchmark limitations (10+10), "
                "human-in-the-loop review panel, and clear separation of display enhancement from model input."
            ),
            "What Is NOT Done (Gaps vs. Full Compliance)": (
                "No multi-center prospective clinical validation, no FDA 510(k)/De Novo submission, no demographic "
                "subgroup fairness audit, and no real-world clinical reader study."
            ),
        },
        {
            "Standard / Framework": "NIfTI-1 / DICOM Spatial Conventions",
            "How the Design Reflects It": (
                "Preserves 4x4 affine and header zooms, reorients canonically to RAS via nibabel, crops/pads without "
                "resizing so mm spacing remains source of truth, and maps exported .nii.gz masks back to original space."
            ),
            "What Is NOT Done (Gaps vs. Full Compliance)": (
                "Does not ingest raw DICOM series directly (requires NIfTI-1 conversion beforehand) and assumes "
                "co-registered skull-stripped BraTS-style inputs."
            ),
        },
        {
            "Standard / Framework": "HIPAA Safe Harbor & India DPDP Act 2023",
            "How the Design Reflects It": (
                "Pre-upload privacy notice & consent gate, in-memory processing only (zero upload disk persistence), "
                "intentional omission of free-text NIfTI headers, and PHI-free SHA-256 audit logging."
            ),
            "What Is NOT Done (Gaps vs. Full Compliance)": (
                "No automated skull-stripping/defacing check to detect facial features, no enterprise IAM/RBAC, "
                "and no formal Data Protection Impact Assessment (DPIA) or Business Associate Agreement (BAA)."
            ),
        },
    ]
    st.dataframe(pd.DataFrame(alignment_rows), use_container_width=True, hide_index=True)
