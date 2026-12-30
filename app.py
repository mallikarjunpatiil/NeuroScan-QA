"""NeuroScan QA — Home Page.

Research-grade brain MRI quality assessment, display enhancement, and
automated BraTS-style tumor segmentation decision-support prototype.
Styled cleanly after the four-stage MRI enhancement & segmentation workflow.
"""

from __future__ import annotations

import streamlit as st

from pipeline.constants import APP_NAME
from ui_common import render_persistent_header

st.set_page_config(
    page_title=f"{APP_NAME} — Home",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

render_persistent_header(f"{APP_NAME}")

st.markdown(
    '<div class="ns-eyebrow-teal">PROJECT OVERVIEW &amp; SYSTEM ARCHITECTURE</div>'
    '<div class="ns-stage-title">An End-to-End MRI Enhancement &amp; SegResNet Segmentation Pipeline</div>',
    unsafe_allow_html=True,
)
st.markdown(
    "Volumetric 3D Brain MRI preprocessing, quantitative image-quality characterization, "
    "CPU-optimized **ONNX Runtime** inference (`SegResNet`, MONAI), and multi-label tumor "
    "ROI segmentation (**WT / TC / ET**). *Research prototype — not a medical device; not for clinical use.*"
)

# Slide-2 inspired KPI strip (honestly attributing reported metrics vs local measured runtime)
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        '<div class="ns-kpi-card">'
        '<div class="ns-kpi-val">~2.3 s</div>'
        '<div class="ns-kpi-lbl">Local CPU inference latency<br>(128³ ONNX Runtime)</div>'
        "</div>",
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        '<div class="ns-kpi-card" style="border-top-color:#B45309;">'
        '<div class="ns-kpi-val">0.789</div>'
        '<div class="ns-kpi-lbl">Reported avg. test Dice*<br>(WT 0.874 · TC 0.775 · ET 0.719)</div>'
        "</div>",
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        '<div class="ns-kpi-card">'
        '<div class="ns-kpi-val">(1,4,128³)</div>'
        '<div class="ns-kpi-lbl">Input MRI tensor contract<br>(T1, T1ce, T2, FLAIR → RAS)</div>'
        "</div>",
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        '<div class="ns-kpi-card" style="border-top-color:#B45309;">'
        '<div class="ns-kpi-val">3 ROIs</div>'
        '<div class="ns-kpi-lbl">Nested BraTS subregions<br>(ET ⊆ TC ⊆ WT)</div>'
        "</div>",
        unsafe_allow_html=True,
    )
st.caption(
    "*BraTS 2020 test-set Dice scores (369 volumes, 295/18/56 split) are as reported by the project team "
    "for the pretrained model and are not re-validated here."
)

st.markdown("---")

# Slide-4 inspired Four-Stage Pipeline
st.markdown(
    '<div class="ns-eyebrow-gold">SYSTEM ARCHITECTURE</div>'
    '<div class="ns-stage-title">Four-Stage Brain MRI Processing Pipeline</div>',
    unsafe_allow_html=True,
)
s1, s2, s3, s4 = st.columns(4)
stages = [
    (
        s1,
        "01",
        "Consent, Upload & Property Analysis",
        "Upload .nii/.nii.gz (or 2D demo PNG), verify SHA-256 hashes, geometry, RMS contrast, sharpness, noise & entropy.",
    ),
    (
        s2,
        "02",
        "QC Gate, Preprocessing & Normalization",
        "Stop-before-inference checks; RAS reorientation; 128³ centred crop/pad (mm preserved); non-zero z-score normalization.",
    ),
    (
        s3,
        "03",
        "ONNX Runtime Inference & Enhancement",
        "CPU-optimized SegResNet ONNX inference (~2.3 s) with optional TTA uncertainty; display-only Denoise + CLAHE.",
    ),
    (
        s4,
        "04",
        "ROI Tumor Segmentation & Report",
        "ET ⊆ TC ⊆ WT hierarchy cleanup, 3-panel mask & 2×3 multi-modality snapshots, mL volumetrics, PDF & .nii.gz exports.",
    ),
]
for col, num, head, desc in stages:
    with col:
        st.markdown(
            f'<div class="ns-stage-card">'
            f'<div class="ns-stage-num">{num}</div>'
            f'<div class="ns-stage-head">{head}</div>'
            f'<div class="ns-stage-desc">{desc}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

st.markdown("")
st.markdown(
    '<div class="ns-eyebrow-gold">CLINICAL RATIONALE</div>'
    '<div class="ns-stage-title">Sub-Modality Selection &amp; Tumor Sensitivity</div>',
    unsafe_allow_html=True,
)
m1, m2, m3, m4 = st.columns(4)
modalities_info = [
    (
        m1,
        "FLAIR",
        "Whole Tumor (WT) / Edema",
        "Suppresses CSF signal — edema and lesion margins stand out brightly; best single modality for whole tumor.",
    ),
    (
        m2,
        "T1ce (Contrast T1)",
        "Enhancing Tumor (ET)",
        "Gadolinium contrast highlights the hyper-vascular active tumor rim. Zero-filled safely if absent (confidence reduced).",
    ),
    (
        m3,
        "T1",
        "Necrotic Core (TC) & Anatomy",
        "Baseline anatomical detail; typically shows a hypo-intense central necrotic/cystic core.",
    ),
    (
        m4,
        "T2",
        "Fluid & Edema Quantification",
        "High sensitivity to tissue water content, complementing FLAIR for peritumoral fluid extent.",
    ),
]
for col, title, sub, desc in modalities_info:
    with col:
        st.markdown(
            f'<div class="ns-modality-card">'
            f'<div class="ns-modality-title">{title}</div>'
            f'<div class="ns-modality-sub">{sub}</div>'
            f'<div class="ns-modality-desc">{desc}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

st.markdown("---")
st.subheader("Intended Use Statement")
col1, col2, col3 = st.columns(3)
with col1:
    st.info(
        "**Intended Use**\n\n"
        "Educational and research demonstration of MRI quality assessment, "
        "display enhancement, and automated tumor region segmentation on brain MRI "
        "(**T1, T1ce, T2, FLAIR**; BraTS-style NIfTI-1)."
    )
with col2:
    st.info(
        "**Intended Users**\n\n"
        "Students, medical-imaging researchers, and radiology reviewers "
        "evaluating AI segmentation outputs in a controlled, non-clinical setting."
    )
with col3:
    st.error(
        "**Not Intended For**\n\n"
        "Diagnosis, treatment planning, triage, or any clinical decision. "
        "All outputs require independent review by a qualified radiologist."
    )
