"""Shared Streamlit UI helpers, clinical styling, banners, and session state."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from pipeline.audit import AuditLogger, utc_iso_timestamp
from pipeline.constants import (
    AI_SUGGESTION_LABEL,
    APP_NAME,
    APP_VERSION,
    DEFAULT_MIN_COMPONENT_VOXELS,
    DEFAULT_MODEL_PATH,
    DEFAULT_THRESHOLD,
    DUMMY_LABEL,
    MODEL_VERSION,
    PERSISTENT_DISCLAIMER,
    REGION_ORDER,
    UNRELIABLE_REMINDER,
)
from pipeline.infer import LoadedModel, ModelNotFoundError, load_dummy_onnx_model, load_onnx_model


def inject_clinical_theme() -> None:
    """Apply clean clinical CSS: dark navy sidebar, light canvas, accessible badges."""
    st.markdown(
        """
        <style>
        /* Main content light background & readable projector typography */
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
            font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
        }
        /* Dark navy sidebar */
        section[data-testid="stSidebar"] {
            background-color: #0F172A;
            color: #F8FAFC;
        }
        section[data-testid="stSidebar"] * {
            color: #E2E8F0;
        }
        section[data-testid="stSidebar"] a {
            color: #5EEAD4 !important;
        }
        /* Persistent top regulatory banner */
        .ns-banner {
            background: #991B1B;
            color: #FFFFFF;
            padding: 0.65rem 1rem;
            border-radius: 6px;
            font-weight: 700;
            font-size: 1.02rem;
            letter-spacing: 0.01em;
            margin-bottom: 1rem;
            border-left: 6px solid #FCA5A5;
        }
        .ns-dummy-banner {
            background: #FEF3C7;
            color: #92400E;
            padding: 0.6rem 1rem;
            border-radius: 6px;
            font-weight: 700;
            font-size: 0.98rem;
            border-left: 6px solid #D97706;
            margin-bottom: 0.8rem;
        }
        .ns-unreliable-banner {
            background: #FEE2E2;
            color: #7F1D1D;
            padding: 0.65rem 1rem;
            border-radius: 6px;
            font-weight: 700;
            font-size: 1.0rem;
            border-left: 6px solid #DC2626;
            margin-bottom: 0.8rem;
        }
        .ns-provenance-bar {
            background: #E2E8F0;
            color: #0F172A;
            padding: 0.5rem 0.9rem;
            border-radius: 6px;
            font-size: 0.92rem;
            margin-bottom: 1rem;
            border-left: 4px solid #0D9488;
        }
        .ns-ai-tag {
            display: inline-block;
            background: #CCFBF1;
            color: #115E59;
            border: 1px solid #0D9488;
            border-radius: 4px;
            padding: 0.15rem 0.5rem;
            font-size: 0.85rem;
            font-weight: 600;
        }
        .badge-pass {
            background: #DCFCE7; color: #166534; padding: 2px 8px;
            border-radius: 4px; font-weight: 700; border: 1px solid #16A34A;
        }
        .badge-warn {
            background: #FEF3C7; color: #92400E; padding: 2px 8px;
            border-radius: 4px; font-weight: 700; border: 1px solid #D97706;
        }
        .badge-fail {
            background: #FEE2E2; color: #991B1B; padding: 2px 8px;
            border-radius: 4px; font-weight: 700; border: 1px solid #DC2626;
        }
        /* Larger readable base text for classroom projector */
        p, li, .stMarkdown {
            font-size: 1.02rem;
        }
        /* PPT-matched presentation snapshot design tokens */
        .ns-eyebrow-gold {
            color: #B45309;
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            margin: 0.35rem 0 0.1rem 0;
        }
        .ns-eyebrow-teal {
            color: #0D9488;
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            margin: 0.35rem 0 0.1rem 0;
        }
        .ns-stage-title {
            color: #0F172A;
            font-size: 1.65rem;
            font-weight: 800;
            line-height: 1.2;
            margin: 0 0 0.85rem 0;
        }
        .ns-dark-frame {
            background: #0F172A;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.14);
            margin-bottom: 0.9rem;
        }
        .ns-cream-card {
            background: #FAF0E1;
            border: 1px solid #F1DEC2;
            border-radius: 10px;
            padding: 0.75rem 1rem;
            color: #1E293B;
            font-size: 0.95rem;
            min-height: 62px;
            display: flex;
            align-items: center;
        }
        .ns-cream-card b {
            color: #B45309;
            margin-right: 0.3rem;
        }
        .ns-kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #0D9488;
            border-radius: 10px;
            padding: 0.9rem 1rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
            height: 100%;
        }
        .ns-kpi-val {
            color: #0F172A;
            font-size: 1.65rem;
            font-weight: 800;
            line-height: 1.15;
        }
        .ns-kpi-lbl {
            color: #475569;
            font-size: 0.86rem;
            font-weight: 600;
            margin-top: 0.25rem;
        }
        .ns-stage-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 5px solid #0F172A;
            border-radius: 10px;
            padding: 0.9rem 1rem;
            height: 100%;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        }
        .ns-stage-num {
            color: #0D9488;
            font-size: 1.25rem;
            font-weight: 800;
            margin-bottom: 0.2rem;
        }
        .ns-stage-head {
            color: #0F172A;
            font-size: 1.02rem;
            font-weight: 800;
            margin-bottom: 0.3rem;
        }
        .ns-stage-desc {
            color: #475569;
            font-size: 0.88rem;
            line-height: 1.4;
        }
        .ns-modality-card {
            background: #FAF0E1;
            border: 1px solid #F1DEC2;
            border-left: 5px solid #B45309;
            border-radius: 10px;
            padding: 0.8rem 0.95rem;
            height: 100%;
        }
        .ns-modality-title {
            color: #0F172A;
            font-size: 1.02rem;
            font-weight: 800;
        }
        .ns-modality-sub {
            color: #B45309;
            font-size: 0.82rem;
            font-weight: 700;
            margin-bottom: 0.3rem;
        }
        .ns-modality-desc {
            color: #334155;
            font-size: 0.87rem;
            line-height: 1.38;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    """Initialize all required session state keys safely."""
    defaults: dict[str, Any] = {
        "consent_given": False,
        "volumes": {},
        "is_synthetic_data": False,
        "qc_report": None,
        "qc_override_used": False,
        "use_dummy_model": False,
        "threshold": DEFAULT_THRESHOLD,
        "tta_enabled": False,
        "min_component_voxels": DEFAULT_MIN_COMPONENT_VOXELS,
        "preprocessed_batch": None,
        "infer_result": None,
        "postprocess_result": None,
        "run_timestamp": None,
        "reviewer_decisions": {
            "reviewer_name": "",
            "comments": "",
            "regions": {r: "Pending" for r in REGION_ORDER},
        },
        "pdf_bytes": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
    if "audit_logger" not in st.session_state:
        st.session_state["audit_logger"] = AuditLogger()


@st.cache_resource(show_spinner=False)
def get_cached_real_model(model_path: str = DEFAULT_MODEL_PATH) -> LoadedModel:
    """Load and cache the real ONNX Runtime model session once across reruns."""
    return load_onnx_model(model_path)


@st.cache_resource(show_spinner=False)
def get_cached_dummy_model() -> LoadedModel:
    """Load and cache the in-memory dummy ONNX session (FOR TESTING ONLY)."""
    return load_dummy_onnx_model()


def get_active_model() -> tuple[LoadedModel | None, str | None]:
    """Return (LoadedModel, error_message) respecting real vs explicit dummy mode."""
    model_path = Path(DEFAULT_MODEL_PATH)
    if model_path.is_file():
        try:
            return get_cached_real_model(str(model_path)), None
        except Exception as exc:
            return None, f"Failed to load '{model_path}': {exc}"

    if st.session_state.get("use_dummy_model", False):
        try:
            return get_cached_dummy_model(), None
        except Exception as exc:
            return None, f"Failed to initialize dummy ONNX model: {exc}"

    return None, (
        f"Real model not found at `{DEFAULT_MODEL_PATH}`. "
        "Please supply `models/model_fp16.onnx`, or enable **Dummy Test Model (FOR TESTING ONLY)** "
        "in the sidebar to exercise the full pipeline with synthetic outputs."
    )


def render_persistent_header(page_title: str) -> None:
    """Render sidebar status and page header."""
    inject_clinical_theme()
    init_session_state()

    with st.sidebar:
        st.markdown(f"### 🧠 {APP_NAME}")
        st.caption(f"Version: `{APP_VERSION}`")
        st.markdown("---")
        real_exists = Path(DEFAULT_MODEL_PATH).is_file()
        if real_exists:
            st.success("Model file detected: `models/model_fp16.onnx`")
        else:
            st.warning("`models/model_fp16.onnx` not found.")
            use_dummy = st.checkbox(
                f"Use Dummy ONNX Model ({DUMMY_LABEL})",
                value=bool(st.session_state.get("use_dummy_model", False)),
                key="sidebar_dummy_toggle",
                help="Allows end-to-end testing without the real FP16 weights. Clearly labeled in all outputs.",
            )
            st.session_state["use_dummy_model"] = use_dummy

        st.markdown("---")
        vols = st.session_state.get("volumes", {})
        st.markdown(f"**Loaded Modalities:** {len(vols)} / 4")
        if vols:
            st.caption(", ".join(vols.keys()))
        qc = st.session_state.get("qc_report")
        if qc is not None:
            st.markdown(f"**QC Gate:** `{qc.overall_status}`")
        if st.session_state.get("infer_result") is not None:
            st.markdown("**Inference:** `Complete`")

        st.markdown("---")
        audit: AuditLogger = st.session_state["audit_logger"]
        st.download_button(
            "Download Audit Log (.jsonl)",
            data=audit.to_jsonl(),
            file_name="neuroscan_qa_audit.jsonl",
            mime="application/x-ndjson",
            use_container_width=True,
        )

    st.title(page_title)


def render_results_provenance_and_warnings() -> None:
    """Show model version, threshold, timestamp, dummy warning, and reliability warning."""
    infer_res = st.session_state.get("infer_result")
    ts = st.session_state.get("run_timestamp") or utc_iso_timestamp()
    thresh = st.session_state.get("threshold", DEFAULT_THRESHOLD)
    model_ver = infer_res.model_version if infer_res is not None else MODEL_VERSION

    st.markdown(
        f'<div class="ns-provenance-bar">'
        f'<b>Model:</b> <code>{model_ver}</code> &nbsp;|&nbsp; '
        f'<b>Threshold:</b> <code>{thresh:.2f}</code> &nbsp;|&nbsp; '
        f'<b>Timestamp (UTC):</b> <code>{ts}</code> &nbsp;|&nbsp; '
        f'<span class="ns-ai-tag">ℹ️ {AI_SUGGESTION_LABEL}</span>'
        f"</div>",
        unsafe_allow_html=True,
    )

    is_dummy = (infer_res is not None and infer_res.is_dummy) or bool(
        st.session_state.get("is_synthetic_data", False)
    )
    if is_dummy:
        st.markdown(
            f'<div class="ns-dummy-banner">🧪 {DUMMY_LABEL} — '
            "Synthetic sample data and/or dummy ONNX test model active. Do not interpret outputs as real segmentations.</div>",
            unsafe_allow_html=True,
        )

    rev_regions = st.session_state.get("reviewer_decisions", {}).get("regions", {})
    any_rejected = any(rev_regions.get(r) == "Reject" for r in REGION_ORDER)
    qc_override = bool(st.session_state.get("qc_override_used", False))
    if any_rejected or qc_override:
        reasons = []
        if qc_override:
            reasons.append("QC Gate FAIL override was used")
        if any_rejected:
            reasons.append("one or more regions marked 'Reject' by reviewer")
        st.markdown(
            f'<div class="ns-unreliable-banner">🛑 {UNRELIABLE_REMINDER} '
            f"({'; '.join(reasons)}).</div>",
            unsafe_allow_html=True,
        )


def status_badge_html(status: str) -> str:
    """Return accessible status badge combining icon + text label + color."""
    if status == "PASS":
        return '<span class="badge-pass">✅ PASS</span>'
    if status == "WARN":
        return '<span class="badge-warn">⚠️ WARN</span>'
    return '<span class="badge-fail">🛑 FAIL</span>'
