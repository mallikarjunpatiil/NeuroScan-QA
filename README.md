# NeuroScan QA

> **Research prototype. Not a medical device. Not for clinical use.**

**NeuroScan QA** is a research-grade MRI quality-enhancement, noise-reduction, and brain-tumor / lumbar-spine region-segmentation decision-support prototype.

- **Web App (Vercel Static Deployment):** Runs **100% client-side in the browser** (`public/` + `vercel.json`) with zero server uploads, real Web Crypto SHA-256 hashing, edge-preserving denoising + tiled CLAHE enhancement, 7 live image-quality metrics, Stage-4 3-panel dark-navy snapshots, interactive 360° 3D relief viewer, reviewer sign-off, printable PDF reports, and downloadable JSON-lines audit logs.
- **Offline 3D NIfTI Pipeline (`pipeline/`):** Retains the full Python 3.10+ volumetric pipeline (`nibabel`, `onnxruntime`, `scipy`, `reportlab`) and `models/model_fp16.onnx` (`SegResNet` BraTS 2020) for local 3D `.nii` / `.nii.gz` inference and `pytest` verification.

Designed to **align with** recognised medical-software and medical-AI engineering practices — **IEC 62304**, **ISO 14971**, **FDA GMLP / CLAIM**, **NIfTI-1 / BraTS conventions**, and **HIPAA Safe Harbor / India DPDP Act 2023** privacy-by-design principles — claiming **alignment only** (never certification, clearance, or clinical validity).

---

## Intended Use
- **Intended use:** Educational and research demonstration of MRI quality assessment, display enhancement, and automated region segmentation on brain MRI (`T1`, `T1ce`, `T2`, `FLAIR`; BraTS-style) and sagittal spine MRI (`STIR`).
- **Intended users:** Students, researchers, and radiology reviewers evaluating AI output.
- **Not intended for:** Diagnosis, treatment planning, triage, or any clinical decision. All outputs require review by a qualified radiologist.

---

## Folder Structure
```text
vercel.json                             # Static deployment configuration (outputDirectory: public)
public/
  index.html                            # Multi-page NeuroScan QA web UI
  styles.css                            # Dark-navy sidebar + light clinical canvas + print PDF layout
  app.js                                # Client-side SHA-256, denoise + CLAHE, metrics, CV heuristics, 3D viewer
  sample_data/                          # 6 synthetic demo MRI PNGs (DUMMY, FOR TESTING ONLY)
pipeline/
  requirements-pipeline.txt             # Pinned Python 3.10+ deps for offline 3D NIfTI ONNX pipeline
  constants.py                          # Shared constants & regulatory labels
  io.py                                 # In-memory NIfTI-1 load, affine checks, SHA-256
  qc.py                                 # Pre-inference QC Gate (PASS / WARN / FAIL)
  preprocess.py                         # RAS reorientation, 128^3 centred crop/pad, z-score
  infer.py                              # ONNX Runtime CPU inference + TTA uncertainty
  postprocess.py                        # ET<=TC<=WT hierarchy, component filter, mL volumetrics
  metrics.py                            # Display-only denoising + CLAHE & 7 quality metrics
  spine_seg.py                          # Sagittal lumbar spine vertebral-body demo heuristic
  report.py                             # In-memory ReportLab PDF report generator
  audit.py                              # In-memory JSON-lines (.jsonl) audit trail
  sample_gen.py                         # Synthetic phantom generator (DUMMY, FOR TESTING ONLY)
models/
  model_fp16.onnx                       # SegResNet ONNX model (used by offline Python pipeline)
sample_data/                            # Synthetic NIfTI & PNG phantoms (DUMMY, FOR TESTING ONLY)
docs/
  model_card.md                         # FDA GMLP / CLAIM aligned Model Card
  risk_register.md                      # ISO 14971 aligned Risk Register
  requirements_traceability.md          # IEC 62304 aligned Traceability Matrix
tests/
  test_pipeline.py                      # pytest unit & integration tests (offline pipeline)
```

---

## Deploy on Vercel
This repository is configured to deploy directly as a zero-build static site via [`vercel.json`](vercel.json):
- **Framework Preset:** Other (`framework: null`)
- **Build Command:** *(empty)*
- **Output Directory:** `public`
- Pushing to `main` on GitHub triggers automatic Vercel deployment in seconds — no Python runtime or Streamlit server is needed.

### Important Distinction (Browser Mode vs. Offline Python 3D ONNX)
- **Vercel Web App (`public/`):** Accepts 2D `.png` / `.jpg` slices (or the 6 built-in synthetic demo images) and runs **Browser Demo Heuristics** locally in JavaScript/Canvas. It does **not** execute the 19 MB 3D `models/model_fp16.onnx` SegResNet model or parse volumetric `.nii` / `.nii.gz` files server-side.
- **Offline 3D Pipeline (`pipeline/`):** For calibrated 3D `.nii` / `.nii.gz` processing, mL volumetrics, and ONNX Runtime CPU execution, install `pipeline/requirements-pipeline.txt` locally:
  ```bash
  python -m venv .venv
  .venv\Scripts\Activate.ps1    # Windows PowerShell (or source .venv/bin/activate on Linux/macOS)
  pip install -r pipeline/requirements-pipeline.txt
  pytest -v
  ```

---

## Local Preview (Static Web App)
Open `public/` with any local static server, for example:
```bash
python -m http.server 8000 --directory public
```
Then visit `http://localhost:8000`.

---

## Known Limitations
- **Not a medical device:** Never use for clinical diagnosis, triage, or treatment decisions.
- **Pretrained model & small benchmark:** Test Dice scores (WT `0.874`, TC `0.775`, ET `0.719`, mean `0.789`) are *as reported by the project team, from the pretrained model's test set, not re-validated here*. A small local evaluation of 10 healthy and 10 pathological volumes detected 8 of 10 pathological cases.
- **Browser heuristics:** Client-side segmentation highlights intensity/structural regions on 2D slices only and cannot determine exact medical cause, malignancy grade, or diagnosis.
- **Zero patient identifiers:** All processing stays in memory; only SHA-256 hashes, pixel geometry, and anonymous metrics are logged.
