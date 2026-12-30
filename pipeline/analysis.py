"""Before/After visual comparison card and non-diagnostic imaging findings summary.

[REQ-REV-01] Renders a side-by-side BEFORE (original scan), AFTER (contoured
AI segmentation with mm bounding box), and zoomed ROI comparison PNG in memory.
[REQ-REV-02] Computes objective, mask-derived imaging observations (location
estimate in RAS, brain volume share, foci count, subregion ratios, descriptive
MRI pattern cues) while explicitly stating that this research prototype CANNOT
diagnose a disease or determine its exact medical cause.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import io

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from pipeline.constants import (
    AI_SUGGESTION_LABEL,
    DUMMY_LABEL,
    REGION_COLORS_HEX,
    REGION_COLORS_RGB,
    REGION_ORDER,
)
from pipeline.metrics import render_overlay_rgb
from pipeline.postprocess import PostprocessResult
from pipeline.preprocess import PreprocessedBatch


@dataclass
class TumorFindingsSummary:
    """Objective, non-diagnostic imaging observations derived from masks."""

    detected: bool
    status_headline: str
    brain_volume_ml: float
    wt_volume_ml: float
    tc_volume_ml: float
    et_volume_ml: float
    wt_brain_percent: float
    hemisphere_location: str
    regions_present: list[str]
    wt_component_count: int
    largest_extent_mm: tuple[float, float, float] | None
    enhancing_fraction_pct: float | None
    edema_to_core_ratio: float | None
    imaging_patterns: list[str] = field(default_factory=list)
    educational_context: str = ""
    cannot_determine_note: str = ""


def _estimate_ras_location(
    wt_ras: np.ndarray,
    brain_bbox_ras: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
) -> str:
    """Estimate approximate anatomical quadrant from RAS voxel coordinates.

    RAS convention: +X = Right, -X = Left, +Y = Anterior, -Y = Posterior,
    +Z = Superior, -Z = Inferior.
    """
    if not np.any(wt_ras):
        return "N/A (no lesion above threshold)"

    coords = np.argwhere(wt_ras)
    cx, cy, cz = coords.mean(axis=0)
    bx = (brain_bbox_ras[0][0] + brain_bbox_ras[0][1]) / 2.0
    by = (brain_bbox_ras[1][0] + brain_bbox_ras[1][1]) / 2.0
    bz = (brain_bbox_ras[2][0] + brain_bbox_ras[2][1]) / 2.0

    # Dead-zone threshold of 4 voxels for midline / central labels
    if cx > bx + 4:
        lr = "Right hemisphere"
    elif cx < bx - 4:
        lr = "Left hemisphere"
    else:
        lr = "Midline / central"

    if cy > by + 4:
        ap = "Anterior"
    elif cy < by - 4:
        ap = "Posterior"
    else:
        ap = "Mid-axial (A/P)"

    if cz > bz + 4:
        si = "Superior"
    elif cz < bz - 4:
        si = "Inferior"
    else:
        si = "Mid-level (S/I)"

    return f"{lr} ({ap}, {si})"


def analyze_tumor_findings(
    post_res: PostprocessResult,
    batch: PreprocessedBatch,
    *,
    threshold: float,
) -> TumorFindingsSummary:
    """Derive objective, non-diagnostic imaging findings from segmentation masks."""
    dx, dy, dz = post_res.voxel_spacing_mm
    vox_ml = (dx * dy * dz) / 1000.0

    # Estimate total non-zero brain mask volume in RAS across present modalities
    ref_shape = next(iter(batch.ras_volumes.values())).shape
    fg = np.zeros(ref_shape, dtype=bool)
    for arr in batch.ras_volumes.values():
        fg |= np.isfinite(arr) & (arr > 0)
    brain_vol_ml = float(np.sum(fg) * vox_ml)

    wt_m = post_res.metrics["WT"]
    tc_m = post_res.metrics["TC"]
    et_m = post_res.metrics["ET"]

    wt_ml = wt_m.volume_ml
    tc_ml = tc_m.volume_ml
    et_ml = et_m.volume_ml

    detected = wt_ml > 0.0
    wt_pct = (wt_ml / brain_vol_ml * 100.0) if brain_vol_ml > 0 else 0.0
    regions_present = [r for r in REGION_ORDER if post_res.metrics[r].volume_ml > 0.0]

    enh_frac = (et_ml / wt_ml * 100.0) if (wt_ml > 0 and et_ml > 0) else (0.0 if detected else None)
    edema_ml = max(wt_ml - tc_ml, 0.0)
    edema_ratio = (edema_ml / tc_ml) if (detected and tc_ml > 0) else None

    location = _estimate_ras_location(
        post_res.masks_ras["WT"],
        batch.crop_meta.brain_bbox_ras,
    )

    patterns: list[str] = []
    missing_mods = batch.missing_modalities

    if not detected:
        headline = f"No abnormal region detected above threshold ({threshold:.2f})."
        patterns.append(
            "No contiguous voxel cluster met the probability threshold and minimum component size."
        )
        patterns.append(
            "A negative AI mask does NOT rule out small, low-contrast, or atypical lesions."
        )
    else:
        headline = (
            f"Abnormal region flagged: {wt_ml:.2f} mL Whole Tumor ({wt_pct:.1f}% of brain volume)"
        )
        if et_ml >= 0.05 and tc_ml > et_ml:
            patterns.append(
                f"Enhancing subregion (ET = {et_ml:.2f} mL, {enh_frac:.1f}% of WT) sits inside "
                f"a non-enhancing core (TC = {tc_ml:.2f} mL) — an enhancing + necrotic/core pattern."
            )
        elif et_ml >= 0.05:
            patterns.append(
                f"Predominantly enhancing subregion detected (ET = {et_ml:.2f} mL, {enh_frac:.1f}% of WT)."
            )
        else:
            if "T1ce" in missing_mods:
                patterns.append(
                    "No Enhancing Tumor (ET) segmented — however, **T1ce is missing**, so contrast enhancement cannot be evaluated."
                )
            else:
                patterns.append(
                    "Non-enhancing abnormal region segmented (no ET component above threshold)."
                )

        if edema_ratio is not None and edema_ratio >= 1.5:
            patterns.append(
                f"Substantial outer WT zone relative to TC (surrounding zone ~{edema_ml:.2f} mL, "
                f"{edema_ratio:.1f}× core) — visually resembles peritumoral edema or infiltrative hyperintensity."
            )
        elif wt_ml > 0 and tc_ml == 0:
            patterns.append(
                "Only outer Whole Tumor (WT) hyperintensity flagged without a separate Tumor Core (TC)."
            )

        if wt_m.component_count > 1:
            patterns.append(
                f"Multifocal appearance: **{wt_m.component_count} separate connected WT components** detected."
            )
        else:
            patterns.append("Single contiguous WT focus detected.")

        if missing_mods:
            patterns.append(
                f"Missing modality caveat ({', '.join(missing_mods)} zero-filled): confidence is reduced."
            )

    edu_context = (
        "Educational MRI pattern note: In brain imaging literature, a focal mass with FLAIR/T2 "
        "hyperintensity and/or enhancement can arise from multiple different conditions — such as "
        "primary brain tumors (glioma, meningioma), metastasis, brain abscess/infection, "
        "demyelination, subacute infarct, or post-treatment changes. This model was trained only "
        "on BraTS glioma segmentation and does NOT classify between these causes."
    )
    cannot_note = (
        "What this prototype CANNOT determine: exact medical cause/etiology, benign vs. malignant "
        "status, tumor grade, infection vs. tumor, or histology/molecular markers. Diagnosis requires "
        "a qualified radiologist, clinical history, and (when indicated) pathology."
    )

    return TumorFindingsSummary(
        detected=detected,
        status_headline=headline,
        brain_volume_ml=brain_vol_ml,
        wt_volume_ml=wt_ml,
        tc_volume_ml=tc_ml,
        et_volume_ml=et_ml,
        wt_brain_percent=wt_pct,
        hemisphere_location=location,
        regions_present=regions_present,
        wt_component_count=wt_m.component_count,
        largest_extent_mm=wt_m.bbox_extent_mm,
        enhancing_fraction_pct=enh_frac,
        edema_to_core_ratio=edema_ratio,
        imaging_patterns=patterns,
        educational_context=edu_context,
        cannot_determine_note=cannot_note,
    )


def _draw_contours_on_rgb(
    rgb: np.ndarray,
    masks_2d: dict[str, np.ndarray],
    enabled_regions: tuple[str, ...],
) -> np.ndarray:
    """Draw crisp 1px outer contours for each active tumor subregion."""
    out = rgb.copy()
    for region in REGION_ORDER:
        if region not in enabled_regions:
            continue
        m = masks_2d.get(region)
        if m is None or not np.any(m):
            continue
        m_u8 = (np.asarray(m, dtype=np.uint8)) * 255
        contours, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        color = REGION_COLORS_RGB[region]
        cv2.drawContours(out, contours, -1, color, thickness=1, lineType=cv2.LINE_AA)
    return out


def render_before_after_comparison_png(
    orig_u8: np.ndarray,
    enh_u8: np.ndarray,
    masks_2d: dict[str, np.ndarray],
    *,
    modality: str,
    plane_label: str,
    slice_idx: int,
    findings: TumorFindingsSummary,
    spacing_2d_mm: tuple[float, float] = (1.0, 1.0),
    enabled_regions: tuple[str, ...] = REGION_ORDER,
    opacity: float = 0.40,
    is_dummy_or_synthetic: bool = False,
    uncertainty_2d: np.ndarray | None = None,
) -> bytes:
    """Render a 3-panel BEFORE / AFTER / ZOOMED ROI comparison PNG in memory."""
    overlay_rgb = render_overlay_rgb(
        enh_u8,
        masks_2d,
        enabled_regions=enabled_regions,
        opacity=opacity,
        uncertainty_2d=uncertainty_2d,
    )
    contoured_rgb = _draw_contours_on_rgb(overlay_rgb, masks_2d, enabled_regions)

    wt_2d = masks_2d.get("WT")
    has_slice_lesion = wt_2d is not None and bool(np.any(wt_2d))

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.7), dpi=150)
    fig.patch.set_facecolor("#0F172A")

    # Panel 1: BEFORE
    axes[0].imshow(orig_u8, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(
        f"BEFORE — Original MRI Scan\n({modality}, {plane_label} slice #{slice_idx})",
        color="#F8FAFC",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    axes[0].axis("off")

    # Panel 2: AFTER
    axes[1].imshow(contoured_rgb)
    axes[1].set_title(
        "AFTER — AI Segmented Region & Contours\n(Display-enhanced + mask overlay)",
        color="#5EEAD4",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    axes[1].axis("off")

    # Panel 3: ZOOMED ROI
    if has_slice_lesion:
        assert wt_2d is not None
        ys, xs = np.where(wt_2d)
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())

        # Physical 2D slice extent on AFTER panel
        w_mm = (x1 - x0 + 1) * float(spacing_2d_mm[0])
        h_mm = (y1 - y0 + 1) * float(spacing_2d_mm[1])
        rect = mpatches.Rectangle(
            (x0 - 2, y0 - 2),
            (x1 - x0 + 5),
            (y1 - y0 + 5),
            linewidth=1.6,
            edgecolor="#5EEAD4",
            facecolor="none",
            linestyle="--",
        )
        axes[1].add_patch(rect)
        axes[1].text(
            x0,
            max(y0 - 6, 8),
            f"{w_mm:.1f} × {h_mm:.1f} mm",
            color="#5EEAD4",
            fontsize=8,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#0F172A", alpha=0.8, edgecolor="none"),
        )

        # Zoom crop around lesion with margin
        pad = max(18, int(max(x1 - x0, y1 - y0) * 0.45))
        h_img, w_img = orig_u8.shape[:2]
        zy0, zy1 = max(0, y0 - pad), min(h_img, y1 + pad + 1)
        zx0, zx1 = max(0, x0 - pad), min(w_img, x1 + pad + 1)
        axes[2].imshow(contoured_rgb[zy0:zy1, zx0:zx1])
        axes[2].set_title(
            f"ZOOMED ROI — Detected Focus\n(Approx. {w_mm:.1f} × {h_mm:.1f} mm on this slice)",
            color="#FACC15",
            fontsize=10.5,
            fontweight="bold",
            pad=8,
        )
    else:
        axes[2].imshow(np.zeros_like(contoured_rgb))
        axes[2].text(
            0.5,
            0.5,
            "No abnormal region\nabove threshold\non this slice",
            color="#CBD5E1",
            fontsize=11,
            ha="center",
            va="center",
            transform=axes[2].transAxes,
        )
        axes[2].set_title(
            "ZOOMED ROI — Detected Focus\n(No lesion on current slice)",
            color="#CBD5E1",
            fontsize=10.5,
            fontweight="bold",
            pad=8,
        )
    axes[2].axis("off")

    # Legend patches
    legend_handles = [
        mpatches.Patch(color=REGION_COLORS_HEX["WT"], label=f"WT ({findings.wt_volume_ml:.2f} mL)"),
        mpatches.Patch(color=REGION_COLORS_HEX["TC"], label=f"TC ({findings.tc_volume_ml:.2f} mL)"),
        mpatches.Patch(color=REGION_COLORS_HEX["ET"], label=f"ET ({findings.et_volume_ml:.2f} mL)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=True,
        facecolor="#1E293B",
        edgecolor="#475569",
        labelcolor="#F8FAFC",
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.065),
    )

    dummy_tag = f"  |  {DUMMY_LABEL}" if is_dummy_or_synthetic else ""
    fig.suptitle(
        f"NeuroScan QA — Before vs. After Scan Comparison{dummy_tag}",
        color="#FFFFFF",
        fontsize=12.5,
        fontweight="bold",
        y=0.97,
    )
    fig.text(
        0.5,
        0.015,
        f"Location (RAS est.): {findings.hemisphere_location}  |  "
        f"{AI_SUGGESTION_LABEL} — NOT a medical diagnosis; exact cause requires radiologist review.",
        ha="center",
        color="#E2E8F0",
        fontsize=8.5,
    )

    plt.subplots_adjust(left=0.02, right=0.98, top=0.80, bottom=0.17, wspace=0.06)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


def render_enhancement_before_after_png(
    orig_u8: np.ndarray,
    enh_u8: np.ndarray,
    *,
    modality: str,
    plane_label: str,
    slice_idx: int,
) -> bytes:
    """Render Slide-5 style BEFORE (Raw) vs AFTER (CLAHE + Denoise) comparison PNG."""
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.0), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")

    axes[0].imshow(orig_u8, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(
        f"BEFORE  ·  Raw {modality} Acquisition",
        color="#0F172A",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    for spine in axes[0].spines.values():
        spine.set_edgecolor("#CBD5E1")
        spine.set_linewidth(1.4)

    axes[1].imshow(enh_u8, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title(
        "AFTER  ·  CLAHE + Denoise Enhancement\n(Display only — never fed to model)",
        color="#0D9488",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    for spine in axes[1].spines.values():
        spine.set_edgecolor("#0D9488")
        spine.set_linewidth(2.4)
    # Sleek bottom label bar on AFTER panel (matching Slide 5)
    axes[1].text(
        0.03,
        0.04,
        "AFTER  —  CLAHE + Denoise",
        color="#E2E8F0",
        fontsize=8.5,
        fontfamily="monospace",
        transform=axes[1].transAxes,
        bbox=dict(boxstyle="square,pad=0.3", facecolor="#0F172A", alpha=0.88, edgecolor="none"),
    )

    fig.suptitle(
        f"Real Slice Sample — {modality} ({plane_label} #{slice_idx})",
        color="#0F172A",
        fontsize=12.5,
        fontweight="bold",
        y=0.97,
    )
    plt.subplots_adjust(left=0.04, right=0.96, top=0.80, bottom=0.04, wspace=0.10)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


def render_slide_3panel_snapshot_png(
    orig_u8: np.ndarray,
    masks_2d: dict[str, np.ndarray],
    *,
    modality: str,
    plane_label: str,
    slice_idx: int,
    wt_volume_ml: float,
    wt_voxels: int,
    is_dummy_or_synthetic: bool = False,
) -> bytes:
    """Render Slide-11 style dark-framed 3-panel snapshot (Original | Red Overlay | Binary Mask)."""
    wt_2d = np.asarray(masks_2d.get("WT", np.zeros_like(orig_u8)), dtype=bool)
    overlay_rgb = np.stack([orig_u8, orig_u8, orig_u8], axis=-1).astype(np.float32)
    if np.any(wt_2d):
        red = np.array([220.0, 38.0, 38.0], dtype=np.float32)
        overlay_rgb[wt_2d] = 0.45 * overlay_rgb[wt_2d] + 0.55 * red
    overlay_u8 = np.clip(overlay_rgb, 0, 255).astype(np.uint8)
    binary_u8 = (wt_2d.astype(np.uint8)) * 255

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.6), dpi=150)
    fig.patch.set_facecolor("#0F172A")

    axes[0].imshow(orig_u8, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(
        f"{modality} Original MRI\n{plane_label} #{slice_idx}",
        color="#E2E8F0",
        fontsize=10,
        pad=8,
    )
    axes[0].axis("off")

    axes[1].imshow(overlay_u8)
    axes[1].set_title(
        f"{modality} + Red Tumor Overlay\n({AI_SUGGESTION_LABEL})",
        color="#93C5FD",
        fontsize=10,
        pad=8,
    )
    axes[1].axis("off")

    axes[2].imshow(binary_u8, cmap="gray", vmin=0, vmax=255)
    axes[2].set_title(
        f"Segmented Tumor Mask\n({wt_volume_ml:.2f} mL  ·  {wt_voxels:,} voxels)",
        color="#86EFAC",
        fontsize=10,
        pad=8,
    )
    axes[2].axis("off")

    dummy_tag = f"  |  {DUMMY_LABEL}" if is_dummy_or_synthetic else ""
    fig.suptitle(
        f"Brain MRI Segmentation — {modality} Snapshot{dummy_tag}",
        color="#60A5FA",
        fontsize=12,
        fontweight="bold",
        y=0.96,
    )
    plt.subplots_adjust(left=0.02, right=0.98, top=0.79, bottom=0.04, wspace=0.04)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


def render_slide_6panel_grid_png(
    ras_volumes: dict[str, np.ndarray],
    masks_ras: dict[str, np.ndarray],
    *,
    axis_idx: int,
    slice_idx: int,
    selected_modality: str,
    is_dummy_or_synthetic: bool = False,
) -> bytes:
    """Render Slide-12 style 2x3 multi-modality & SegResNet ROI diagnostic grid."""
    from pipeline.metrics import extract_2d_slice, normalize_slice_to_uint8

    ref_vol = next(iter(ras_volumes.values()))
    ref_shape = ref_vol.shape
    sample_sl = extract_2d_slice(ref_vol, axis=axis_idx, slice_idx=slice_idx)
    h, w = sample_sl.shape

    def _get_mod_u8(mod: str) -> tuple[np.ndarray, bool]:
        if mod in ras_volumes:
            sl = extract_2d_slice(ras_volumes[mod], axis=axis_idx, slice_idx=slice_idx)
            return normalize_slice_to_uint8(sl), True
        return np.zeros((h, w), dtype=np.uint8), False

    t1_u8, has_t1 = _get_mod_u8("T1")
    t1ce_u8, has_t1ce = _get_mod_u8("T1ce")
    t2_u8, has_t2 = _get_mod_u8("T2")
    flair_u8, has_flair = _get_mod_u8("FLAIR")
    sel_u8, _ = _get_mod_u8(selected_modality)

    masks_2d = {
        r: extract_2d_slice(masks_ras[r], axis=axis_idx, slice_idx=slice_idx)
        for r in REGION_ORDER
    }

    # Panel 5: High-Clarity SegResNet ROI Mask (1: Core=Red, 2: Edema=Green, 4: ET=Blue)
    wt_b = np.asarray(masks_2d["WT"], dtype=bool)
    tc_b = np.asarray(masks_2d["TC"], dtype=bool)
    et_b = np.asarray(masks_2d["ET"], dtype=bool)
    roi_rgb = np.stack([sel_u8, sel_u8, sel_u8], axis=-1).astype(np.float32) * 0.85
    roi_rgb[wt_b] = [22.0, 163.0, 74.0]    # Edema / outer WT (green)
    roi_rgb[tc_b] = [185.0, 28.0, 28.0]    # Core / NCR (red)
    roi_rgb[et_b] = [37.0, 99.0, 235.0]    # Enhancing Tumor (blue)
    roi_u8 = np.clip(roi_rgb, 0, 255).astype(np.uint8)

    # Panel 6: Selected Modality + Translucent WT/TC/ET Overlay
    sel_overlay = render_overlay_rgb(sel_u8, masks_2d, enabled_regions=REGION_ORDER, opacity=0.50)

    fig, axes = plt.subplots(2, 3, figsize=(11.8, 7.6), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")

    panels = [
        (0, 0, t1_u8, "1. T1 Sequence\n[Baseline Anatomy / Core]", has_t1),
        (0, 1, t1ce_u8, "2. T1ce (Contrast-Enhanced)\n[Active Enhancing Rim (ET)]", has_t1ce),
        (0, 2, t2_u8, "3. T2 Sequence\n[Fluid & Edema Sensitivity]", has_t2),
        (1, 0, flair_u8, "4. Native FLAIR Sequence\n[Primary Modality for WT]", has_flair),
        (1, 1, roi_u8, "5. High-Clarity SegResNet ROI Mask\n[Core: Red, Edema: Green, ET: Blue]", True),
        (1, 2, sel_overlay, f"6. Modality Sensitivity & ROI Overlay\n★ Selected: {selected_modality}", True),
    ]

    for r_i, c_i, img, title, present in panels:
        ax = axes[r_i, c_i]
        ax.set_facecolor("#000000")
        if present:
            if img.ndim == 2:
                ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            else:
                ax.imshow(img)
        else:
            ax.imshow(np.zeros((h, w), dtype=np.uint8), cmap="gray", vmin=0, vmax=255)
            ax.text(
                0.5,
                0.5,
                "Modality not provided\n(zero-filled in model)",
                color="#94A3B8",
                fontsize=9.5,
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
        ax.set_title(title, color="#0F172A", fontsize=9.2, fontweight="bold", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])

    dummy_tag = f"  [{DUMMY_LABEL}]" if is_dummy_or_synthetic else ""
    fig.suptitle(
        f"Multi-Modality Brain MRI & SegResNet ROI Grid — Slice #{slice_idx}{dummy_tag}",
        color="#0F172A",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    plt.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.03, wspace=0.06, hspace=0.26)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


def _extract_surface_points(
    mask_3d: np.ndarray,
    *,
    max_points: int = 1600,
    stride: int = 1,
) -> np.ndarray:
    """Extract outer 3D boundary coordinates (N, 3) from a binary volume."""
    from scipy import ndimage

    sub = np.asarray(mask_3d[::stride, ::stride, ::stride], dtype=bool)
    if not np.any(sub):
        return np.zeros((0, 3), dtype=np.float32)

    eroded = ndimage.binary_erosion(sub)
    surface = sub & ~eroded
    if not np.any(surface):
        surface = sub
    coords = np.argwhere(surface).astype(np.float32) * float(stride)
    if len(coords) > max_points:
        step = max(1, int(np.ceil(len(coords) / max_points)))
        coords = coords[::step]
        if len(coords) > max_points:
            idx = np.linspace(0, len(coords) - 1, max_points, dtype=int)
            coords = coords[idx]
    return coords


def _prepare_3d_point_clouds(
    ras_volumes: dict[str, np.ndarray],
    masks_ras: dict[str, np.ndarray],
    spacing_mm: tuple[float, float, float],
) -> tuple[dict[str, np.ndarray], float]:
    """Build centered physical-mm surface point clouds for brain, WT, TC, ET."""
    ref = next(iter(ras_volumes.values()))
    fg = np.zeros(ref.shape, dtype=bool)
    for arr in ras_volumes.values():
        fg |= np.isfinite(arr) & (arr > 0)

    sx, sy, sz = (float(s) for s in spacing_mm)
    scale = np.array([sx, sy, sz], dtype=np.float32)

    brain_pts = _extract_surface_points(fg, max_points=2200, stride=3) * scale
    if len(brain_pts) > 0:
        center = brain_pts.mean(axis=0)
    else:
        center = (np.array(ref.shape, dtype=np.float32) * scale) / 2.0

    clouds: dict[str, np.ndarray] = {"Brain": brain_pts - center}
    for region, max_p, st_r in (("WT", 1400, 1), ("TC", 1000, 1), ("ET", 800, 1)):
        pts = _extract_surface_points(masks_ras[region], max_points=max_p, stride=st_r) * scale
        clouds[region] = pts - center if len(pts) > 0 else np.zeros((0, 3), dtype=np.float32)

    max_radius = float(np.max(np.abs(brain_pts - center))) if len(brain_pts) > 0 else 80.0
    return clouds, max(max_radius, 20.0)


def render_3d_brain_tumor_png(
    ras_volumes: dict[str, np.ndarray],
    masks_ras: dict[str, np.ndarray],
    post_res: PostprocessResult,
    *,
    is_dummy_or_synthetic: bool = False,
) -> bytes:
    """Render a 3-angle 3D glass-brain & tumor surface visualization PNG."""
    clouds, max_r = _prepare_3d_point_clouds(
        ras_volumes, masks_ras, post_res.voxel_spacing_mm
    )
    fig = plt.figure(figsize=(12.6, 4.6), dpi=140, facecolor="#0F172A")

    views = [
        ("3D Isometric View", 22, -55),
        ("Top (Superior) View", 85, -90),
        ("Front (Anterior) View", 5, 0),
    ]
    colors_map = {
        "Brain": ("#CBD5E1", 0.14, 2.4),
        "WT": (REGION_COLORS_HEX["WT"], 0.22, 4.5),
        "TC": (REGION_COLORS_HEX["TC"], 0.65, 6.5),
        "ET": (REGION_COLORS_HEX["ET"], 0.95, 8.5),
    }

    for i, (title, elev, azim) in enumerate(views, start=1):
        ax = fig.add_subplot(1, 3, i, projection="3d", facecolor="#0F172A")
        for layer in ("Brain", "WT", "TC", "ET"):
            pts = clouds[layer]
            if len(pts) == 0:
                continue
            col, alpha, size = colors_map[layer]
            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                pts[:, 2],
                c=col,
                alpha=alpha,
                s=size,
                depthshade=True,
                linewidths=0,
            )
        ax.set_xlim(-max_r, max_r)
        ax.set_ylim(-max_r, max_r)
        ax.set_zlim(-max_r, max_r)
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(title, color="#5EEAD4", fontsize=10.5, fontweight="bold", pad=2)
        ax.set_axis_off()

    legend_handles = [
        mpatches.Patch(color="#94A3B8", alpha=0.5, label="Brain Shell"),
        mpatches.Patch(color=REGION_COLORS_HEX["WT"], label=f"WT ({post_res.metrics['WT'].volume_ml:.2f} mL)"),
        mpatches.Patch(color=REGION_COLORS_HEX["TC"], label=f"TC ({post_res.metrics['TC'].volume_ml:.2f} mL)"),
        mpatches.Patch(color=REGION_COLORS_HEX["ET"], label=f"ET ({post_res.metrics['ET'].volume_ml:.2f} mL)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        facecolor="#1E293B",
        edgecolor="#475569",
        labelcolor="#F8FAFC",
        fontsize=9.2,
        bbox_to_anchor=(0.5, 0.03),
    )

    dummy_tag = f"  |  {DUMMY_LABEL}" if is_dummy_or_synthetic else ""
    fig.suptitle(
        f"NeuroScan QA — 3D Brain & Tumor Surface Reconstruction{dummy_tag}",
        color="#F8FAFC",
        fontsize=12.5,
        fontweight="bold",
        y=0.96,
    )
    plt.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.14, wspace=0.02)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


def build_interactive_3d_html(
    ras_volumes: dict[str, np.ndarray],
    masks_ras: dict[str, np.ndarray],
    post_res: PostprocessResult,
) -> str:
    """Return a self-contained offline HTML5 Canvas 3D drag-to-rotate viewer."""
    import json

    clouds, max_r = _prepare_3d_point_clouds(
        ras_volumes, masks_ras, post_res.voxel_spacing_mm
    )
    payload = {
        layer: np.round(pts, 1).tolist()
        for layer, pts in clouds.items()
    }
    wt_ml = round(post_res.metrics["WT"].volume_ml, 2)
    tc_ml = round(post_res.metrics["TC"].volume_ml, 2)
    et_ml = round(post_res.metrics["ET"].volume_ml, 2)
    data_json = json.dumps(payload)

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  body {{
    margin: 0; background: #0F172A; color: #F8FAFC;
    font-family: "Inter", "Segoe UI", system-ui, sans-serif;
    overflow: hidden;
  }}
  .bar {{
    display: flex; align-items: center; justify-content: space-between;
    padding: 8px 14px; background: #1E293B; border-bottom: 1px solid #334155;
    font-size: 13px; flex-wrap: wrap; gap: 8px;
  }}
  .toggles label {{
    margin-right: 12px; cursor: pointer; user-select: none; font-weight: 600;
  }}
  button {{
    background: #0D9488; color: #FFF; border: none; border-radius: 6px;
    padding: 5px 12px; font-weight: 700; cursor: pointer;
  }}
  button:hover {{ background: #0F766E; }}
  canvas {{ display: block; width: 100%; height: 410px; cursor: grab; }}
  canvas:active {{ cursor: grabbing; }}
  .hint {{
    text-align: center; font-size: 11.5px; color: #94A3B8; padding: 4px 0 6px 0;
  }}
</style>
</head>
<body>
<div class="bar">
  <div class="toggles">
    <label style="color:#CBD5E1;"><input type="checkbox" id="chkBrain" checked> Brain Shell</label>
    <label style="color:#FACC15;"><input type="checkbox" id="chkWT" checked> WT ({wt_ml} mL)</label>
    <label style="color:#F87171;"><input type="checkbox" id="chkTC" checked> TC ({tc_ml} mL)</label>
    <label style="color:#60A5FA;"><input type="checkbox" id="chkET" checked> ET ({et_ml} mL)</label>
  </div>
  <button id="btnReset">Reset 3D View</button>
</div>
<canvas id="c"></canvas>
<div class="hint">Drag to rotate 360° in 3D &nbsp;·&nbsp; Scroll to zoom &nbsp;·&nbsp; Toggle regions above</div>
<script>
const CLOUDS = {data_json};
const MAX_R = {max_r:.2f};
const canvas = document.getElementById("c");
const ctx = canvas.getContext("2d");

let yaw = -0.75, pitch = 0.35, zoom = 1.0;
let dragging = false, lastX = 0, lastY = 0;

function resize() {{
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = w * dpr; canvas.height = h * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}}

function draw() {{
  const w = canvas.clientWidth, h = canvas.clientHeight;
  ctx.fillStyle = "#0F172A";
  ctx.fillRect(0, 0, w, h);

  const cosY = Math.cos(yaw), sinY = Math.sin(yaw);
  const cosP = Math.cos(pitch), sinP = Math.sin(pitch);
  const scale = (Math.min(w, h) * 0.39 / MAX_R) * zoom;
  const cx = w / 2, cy = h / 2;

  const layers = [
    ["Brain", "chkBrain", "rgba(148,163,184,0.20)", 1.7],
    ["WT", "chkWT", "rgba(250,204,21,0.58)", 2.8],
    ["TC", "chkTC", "rgba(220,38,38,0.82)", 3.2],
    ["ET", "chkET", "rgba(59,130,246,0.95)", 3.6],
  ];

  const drawList = [];
  for (const [name, id, color, baseSize] of layers) {{
    if (!document.getElementById(id).checked) continue;
    const pts = CLOUDS[name] || [];
    for (let i = 0; i < pts.length; i++) {{
      const p = pts[i];
      // Rotate Y then X (Z up in RAS)
      const rx = p[0] * cosY - p[1] * sinY;
      const ry0 = p[0] * sinY + p[1] * cosY;
      const rz = p[2] * cosP - ry0 * sinP;
      const depth = p[2] * sinP + ry0 * cosP;
      const persp = 1.0 / (1.0 - depth / (MAX_R * 4.5));
      drawList.push([depth, cx + rx * scale * persp, cy - rz * scale * persp, baseSize * persp, color]);
    }}
  }}
  drawList.sort((a, b) => a[0] - b[0]);

  for (let i = 0; i < drawList.length; i++) {{
    const d = drawList[i];
    ctx.fillStyle = d[4];
    ctx.beginPath();
    ctx.arc(d[1], d[2], d[3], 0, 6.28318);
    ctx.fill();
  }}
}}

canvas.addEventListener("pointerdown", e => {{ dragging = true; lastX = e.clientX; lastY = e.clientY; canvas.setPointerCapture(e.pointerId); }});
canvas.addEventListener("pointermove", e => {{
  if (!dragging) return;
  yaw += (e.clientX - lastX) * 0.008;
  pitch = Math.max(-1.5, Math.min(1.5, pitch + (e.clientY - lastY) * 0.008));
  lastX = e.clientX; lastY = e.clientY;
  draw();
}});
canvas.addEventListener("pointerup", () => {{ dragging = false; }});
canvas.addEventListener("wheel", e => {{
  e.preventDefault();
  zoom = Math.max(0.5, Math.min(2.8, zoom * (e.deltaY > 0 ? 0.92 : 1.09)));
  draw();
}}, {{ passive: false }});

["chkBrain", "chkWT", "chkTC", "chkET"].forEach(id => document.getElementById(id).addEventListener("change", draw));
document.getElementById("btnReset").addEventListener("click", () => {{ yaw = -0.75; pitch = 0.35; zoom = 1.0; draw(); }});
window.addEventListener("resize", resize);
resize();
</script>
</body>
</html>"""
