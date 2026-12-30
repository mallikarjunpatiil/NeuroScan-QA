"""In-memory PDF report generator (ReportLab) for NeuroScan QA.

[REQ-REP-01] Generates a downloadable PDF report purely in memory.
[REQ-REP-02] Includes intended-use disclaimer, SHA-256 file hashes, model
metadata, QC summary, key overlay slice images, volumetric table (in mL),
reviewer decisions, ISO 8601 timestamp, and safety warnings.
[REQ-PRIV-03] Contains zero patient identifiers.
"""

from __future__ import annotations

import io
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from pipeline.constants import (
    AI_SUGGESTION_LABEL,
    APP_NAME,
    DUMMY_LABEL,
    REGION_NAMES,
    REGION_ORDER,
    REPORT_DISCLAIMER,
    UNRELIABLE_REMINDER,
)
from pipeline.infer import InferenceResult
from pipeline.io import ModalityVolume
from pipeline.metrics import (
    enhance_slice_for_display,
    extract_2d_slice,
    render_overlay_rgb,
)
from pipeline.postprocess import PostprocessResult
from pipeline.qc import QCReport


def _pick_key_slice_indices(
    masks_ras: dict[str, np.ndarray],
    vol_shape: tuple[int, int, int],
) -> tuple[int, int, int]:
    """Choose representative (sagittal, coronal, axial) slice indices."""
    wt = masks_ras.get("WT")
    if wt is not None and np.any(wt):
        coords = np.argwhere(wt)
        center = coords.mean(axis=0).astype(int)
        return int(center[0]), int(center[1]), int(center[2])
    return vol_shape[0] // 2, vol_shape[1] // 2, vol_shape[2] // 2


def _render_key_slices_png(
    ras_volumes: dict[str, np.ndarray],
    postprocess_result: PostprocessResult,
) -> bytes:
    """Render Axial, Coronal, and Sagittal enhanced+overlay slices to PNG bytes."""
    display_mod = next(
        (m for m in ("FLAIR", "T1ce", "T2", "T1") if m in ras_volumes),
        next(iter(ras_volumes.keys())),
    )
    vol = ras_volumes[display_mod]
    ix, iy, iz = _pick_key_slice_indices(postprocess_result.masks_ras, vol.shape)

    views = [
        ("Axial (Z)", 2, iz),
        ("Coronal (Y)", 1, iy),
        ("Sagittal (X)", 0, ix),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), dpi=140)
    for ax, (title, axis_idx, s_idx) in zip(axes, views):
        raw_sl = extract_2d_slice(vol, axis=axis_idx, slice_idx=s_idx)
        enh_u8 = enhance_slice_for_display(raw_sl)
        masks_2d = {
            r: extract_2d_slice(postprocess_result.masks_ras[r], axis=axis_idx, slice_idx=s_idx)
            for r in REGION_ORDER
        }
        overlay = render_overlay_rgb(enh_u8, masks_2d, opacity=0.45)
        ax.imshow(overlay)
        ax.set_title(f"{title} #{s_idx} ({display_mod})", fontsize=9, fontweight="bold")
        ax.axis("off")

    fig.suptitle(
        "Key Slices: Display-Enhanced MRI + AI Overlay (WT=Yellow, TC=Red, ET=Blue)",
        fontsize=10,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def generate_pdf_report(
    *,
    timestamp_iso: str,
    volumes: dict[str, ModalityVolume],
    qc_report: QCReport,
    qc_override_used: bool,
    infer_result: InferenceResult,
    postprocess_result: PostprocessResult,
    ras_volumes: dict[str, np.ndarray],
    reviewer_decisions: dict[str, Any],
    is_synthetic_data: bool = False,
) -> bytes:
    """Build the complete NeuroScan QA PDF report in memory and return bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title=f"{APP_NAME} Research Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "NS_Title",
        parent=styles["Heading1"],
        fontSize=16,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "NS_H2",
        parent=styles["Heading2"],
        fontSize=11.5,
        textColor=colors.HexColor("#0D9488"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "NS_Body",
        parent=styles["Normal"],
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#1E293B"),
    )
    warn_box_style = ParagraphStyle(
        "NS_WarnBox",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=12.5,
        textColor=colors.HexColor("#991B1B"),
        backColor=colors.HexColor("#FEE2E2"),
        borderPadding=6,
    )

    story: list[Any] = []

    # Header & mandatory disclaimer
    story.append(Paragraph(f"{APP_NAME} — Quantitative MRI & Segmentation Report", title_style))
    story.append(
        Paragraph(
            f"<b>DISCLAIMER:</b> {REPORT_DISCLAIMER}. Not for diagnosis, treatment planning, triage, "
            "or clinical decision-making. All outputs require review by a qualified radiologist.",
            warn_box_style,
        )
    )
    story.append(Spacer(1, 6))

    is_dummy_run = infer_result.is_dummy or is_synthetic_data
    if is_dummy_run:
        story.append(
            Paragraph(
                f"<b>SYNTHETIC / TEST MODE NOTICE:</b> {DUMMY_LABEL} — "
                f"synthetic_data={is_synthetic_data}, dummy_model={infer_result.is_dummy}.",
                warn_box_style,
            )
        )
        story.append(Spacer(1, 6))

    any_rejected = any(
        (reviewer_decisions.get("regions", {}).get(r) == "Reject")
        for r in REGION_ORDER
    )
    if qc_override_used or any_rejected:
        reasons = []
        if qc_override_used:
            reasons.append("QC Gate FAIL was overridden")
        if any_rejected:
            reasons.append("one or more regions were marked Reject by reviewer")
        story.append(
            Paragraph(
                f"<b>SAFETY REMINDER:</b> {UNRELIABLE_REMINDER} ({'; '.join(reasons)}.)",
                warn_box_style,
            )
        )
        story.append(Spacer(1, 6))

    # Intended Use & Provenance
    story.append(Paragraph("1. Intended Use & Run Provenance", h2_style))
    story.append(
        Paragraph(
            "Intended use: educational and research demonstration of MRI quality assessment, "
            "display enhancement, and automated BraTS-style tumor region segmentation (WT, TC, ET). "
            "No patient identifiers are collected, stored, or printed in this report.",
            body_style,
        )
    )
    story.append(Spacer(1, 4))

    meta_rows = [
        ["Field", "Value"],
        ["Timestamp (ISO 8601 UTC)", timestamp_iso],
        ["Model Version", infer_result.model_version],
        ["Model SHA-256", infer_result.model_hash],
        ["ONNX Runtime (CPU)", infer_result.runtime_version],
        ["Probability Threshold", f"{infer_result.threshold:.2f}"],
        ["TTA Flip Averaging", f"{infer_result.tta_enabled} ({infer_result.tta_passes} pass(es))"],
        ["Inference Time (ms)", f"{infer_result.inference_time_ms:.1f} ms"],
        ["Min Component Filter", f"{postprocess_result.min_component_voxels} voxels"],
    ]
    meta_table = Table(meta_rows, colWidths=[2.0 * inch, 5.1 * inch])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(meta_table)

    # Input File Hashes (de-identified)
    story.append(Paragraph("2. Input Modalities & SHA-256 File Hashes (No Patient Identifiers)", h2_style))
    file_rows = [["Modality", "Shape", "Spacing (mm)", "Orient", "SHA-256 Digest"]]
    for mod, vol in volumes.items():
        sp_str = f"{vol.voxel_spacing[0]:.2f} x {vol.voxel_spacing[1]:.2f} x {vol.voxel_spacing[2]:.2f}"
        file_rows.append(
            [
                mod,
                str(vol.shape),
                sp_str,
                "".join(vol.axcodes),
                vol.sha256,
            ]
        )
    file_table = Table(file_rows, colWidths=[0.8 * inch, 1.0 * inch, 1.2 * inch, 0.6 * inch, 3.5 * inch])
    file_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 7.2),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ]
        )
    )
    story.append(file_table)

    # QC Gate Summary
    story.append(Paragraph("3. Quality Control (QC) Gate Summary", h2_style))
    story.append(
        Paragraph(
            f"Overall QC Status: <b>{qc_report.overall_status}</b> | "
            f"FAIL Override Used: <b>{'YES' if qc_override_used else 'No'}</b>",
            body_style,
        )
    )
    story.append(Spacer(1, 4))
    qc_rows = [["Check", "Status", "Summary"]]
    for chk in qc_report.checks:
        qc_rows.append([chk.name, chk.status, Paragraph(chk.summary, body_style)])
    qc_table = Table(qc_rows, colWidths=[1.9 * inch, 0.8 * inch, 4.4 * inch])
    qc_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(qc_table)

    # Quantitative Volumetrics
    story.append(Paragraph(f"4. Quantitative Segmentation Summary ({AI_SUGGESTION_LABEL})", h2_style))
    vol_rows = [["Region", "Volume (mL)", "Components", "Removed (<min)", "Bounding Box Extent (mm)"]]
    for r in REGION_ORDER:
        rm = postprocess_result.metrics[r]
        if rm.bbox_extent_mm is not None:
            bbox_str = (
                f"{rm.bbox_extent_mm[0]:.1f} x {rm.bbox_extent_mm[1]:.1f} x {rm.bbox_extent_mm[2]:.1f} mm"
            )
        else:
            bbox_str = "Empty (0.0 mL)"
        vol_rows.append(
            [
                REGION_NAMES[r],
                f"{rm.volume_ml:.3f} mL",
                str(rm.component_count),
                str(rm.components_removed),
                bbox_str,
            ]
        )
    vol_table = Table(vol_rows, colWidths=[1.7 * inch, 1.1 * inch, 1.0 * inch, 1.1 * inch, 2.2 * inch])
    vol_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0D9488")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ]
        )
    )
    story.append(vol_table)

    # Key Slices Figure
    story.append(Paragraph("5. Key Slice Visualisations (Display-Enhanced + AI Overlay)", h2_style))
    png_bytes = _render_key_slices_png(ras_volumes, postprocess_result)
    rl_img = RLImage(io.BytesIO(png_bytes), width=7.0 * inch, height=2.4 * inch)
    story.append(rl_img)
    story.append(
        Paragraph(
            "<i>Caption: Axial, Coronal, and Sagittal views of display-enhanced MRI (denoising + CLAHE; "
            "never fed to model) overlaid with WT (yellow), TC (red), and ET (blue).</i>",
            body_style,
        )
    )

    # Reviewer Decision
    story.append(Paragraph("6. Radiologist / Reviewer Assessment", h2_style))
    rev_name = reviewer_decisions.get("reviewer_name") or "Not specified"
    rev_comment = reviewer_decisions.get("comments") or "No comments recorded."
    rev_regions = reviewer_decisions.get("regions", {})
    rev_rows = [["Region", "Reviewer Decision"]]
    for r in REGION_ORDER:
        rev_rows.append([REGION_NAMES[r], rev_regions.get(r, "Pending review")])
    rev_table = Table(rev_rows, colWidths=[2.5 * inch, 4.6 * inch])
    rev_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ]
        )
    )
    story.append(rev_table)
    story.append(Spacer(1, 4))
    story.append(Paragraph(f"<b>Reviewer Name:</b> {rev_name}", body_style))
    story.append(Paragraph(f"<b>Reviewer Comments:</b> {rev_comment}", body_style))
    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            f"<i>End of Report — {REPORT_DISCLAIMER}. Generated {timestamp_iso}.</i>",
            body_style,
        )
    )

    doc.build(story)
    return buf.getvalue()
