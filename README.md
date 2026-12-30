# NeuroScan QA

> **Research prototype. Not a medical device. Not for clinical use.**

**NeuroScan QA** is a research-grade brain MRI quality-assessment, display-enhancement, and automated tumor subregion segmentation (**Whole Tumor [WT]**, **Tumor Core [TC]**, **Enhancing Tumor [ET]**) decision-support prototype built with Streamlit and ONNX Runtime (CPU).

It is designed to **align with** recognised medical-software and medical-AI engineering practices — **IEC 62304**, **ISO 14971**, **FDA GMLP / CLAIM**, **NIfTI-1 / BraTS conventions**, and **HIPAA Safe Harbor / India DPDP Act 2023** privacy-by-design principles — while claiming **alignment only** (never certification, clearance, or clinical validity).

---

## Intended Use
- **Intended use:** Educational and research demonstration of MRI quality assessment, display enhancement, and automated tumor region segmentation on brain MRI (`T1`, `T1ce`, `T2`, `FLAIR`; BraTS-style NIfTI-1).
- **Intended users:** Students, researchers, and radiology reviewers evaluating AI output.
- **Not intended for:** Diagnosis, treatment planning, triage, or any clinical decision. All outputs require review by a qualified radiologist.

---

## Folder Structure
```text
app.py                                  # Home page (Intended Use & workflow overview)
ui_common.py                            # Persistent banner, clinical styling, session state
pages/
  1_Consent_and_Upload.py               # Privacy notice, consent gate, NIfTI upload & hashes
  2_QC_Gate.py                          # Stop-before-inference QC checks & ONNX execution
  3_Segmentation_Review.py              # 3-panel viewer, enhancement metrics, clinician review
  4_Quantitative_Report.py              # mL volumetrics, PDF report, .nii.gz & JSON exports
  5_Model_Card_and_Compliance.py        # Model Card, ISO 14971 risks, IEC 62304 traceability
pipeline/
  constants.py                          # Shared constants & regulatory labels
  io.py                                 # In-memory NIfTI-1 load, affine checks, SHA-256
  qc.py                                 # Pre-inference QC Gate (PASS / WARN / FAIL)
  preprocess.py                         # RAS reorientation, 128^3 centred crop/pad, z-score
  infer.py                              # ONNX Runtime CPU inference + TTA uncertainty
  postprocess.py                        # ET<=TC<=WT hierarchy, component filter, mL volumetrics
  metrics.py                            # Display-only denoising + CLAHE & 7 quality metrics
  report.py                             # In-memory ReportLab PDF report generator
  audit.py                              # In-memory JSON-lines (.jsonl) audit trail
  sample_gen.py                         # Synthetic phantom generator (DUMMY, FOR TESTING ONLY)
models/
  model_fp16.onnx                       # User-supplied SegResNet FP16 model (graceful fallback)
sample_data/                            # Synthetic phantom NIfTI files (DUMMY, FOR TESTING ONLY)
docs/
  model_card.md
  risk_register.md
  requirements_traceability.md
tests/
  test_pipeline.py                      # pytest unit & integration tests
requirements.txt                        # Pinned Python 3.10+ dependencies
```

---

## Setup & Local Run (Python 3.10+)

1. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate
   ```

2. **Install pinned dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Supply your ONNX model (optional for testing):**
   Place your exported `SegResNet (MONAI)` FP16 ONNX model at `models/model_fp16.onnx`.
   - Expected input: `(1, 4, 128, 128, 128)` (`float16`), channel order `(T1, T1ce, T2, FLAIR)`
   - Expected output: `(1, 3, 128, 128, 128)` (`0=TC, 1=WT, 2=ET`)
   - If `models/model_fp16.onnx` is absent, the app fails gracefully and lets you enable **Dummy Test Mode (`DUMMY, FOR TESTING ONLY`)** in the sidebar to test the pipeline end to end.

4. **Generate sample data (optional, synthetic phantom):**
   ```bash
   python -c "from pathlib import Path; from pipeline.sample_gen import generate_synthetic_brats_case; Path('sample_data').mkdir(exist_ok=True); [Path('sample_data', fn).write_bytes(b) for fn, b in generate_synthetic_brats_case().values()]"
   ```

5. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

6. **Run the pytest test suite:**
   ```bash
   pytest -v
   ```

---

## Deployment

### Streamlit Community Cloud
1. Push this repository to GitHub (excluding patient data; include `models/model_fp16.onnx` via Git LFS if under size limits, or fetch at startup from trusted artifact storage).
2. On [share.streamlit.io](https://share.streamlit.io), select your repository, branch, and main file path `app.py`.
3. Choose Python 3.10 or 3.11 in Advanced Settings and deploy. `requirements.txt` and `.streamlit/config.toml` are picked up automatically.

### Hugging Face Spaces (Streamlit SDK)
1. Create a new Space on Hugging Face with **SDK = Streamlit** and Python `3.10` or `3.11`.
2. Push all project files (`app.py`, `pages/`, `pipeline/`, `docs/`, `.streamlit/config.toml`, `requirements.txt`, and optionally `models/model_fp16.onnx`).
3. Hugging Face Spaces automatically installs `requirements.txt` and launches `streamlit run app.py`.

---

## Known Limitations
- **Not a medical device:** Never use for clinical diagnosis, triage, or treatment decisions.
- **Pretrained model & small benchmark:** Test Dice scores (WT 0.874, TC 0.775, ET 0.719, mean 0.789) are as reported by the project team on the BraTS 2020 test set (56 volumes) and are not re-validated here. A small local evaluation of 10 healthy and 10 pathological volumes detected 8 of 10 pathological cases.
- **Crop & domain constraints:** Centred `128³` cropping without resampling preserves voxel spacing in mm, but brains exceeding `128³` can clip peripheral lesions; missing modalities (especially T1ce) reduce confidence; thick-slice (>3 mm) or non-BraTS protocols are out-of-distribution.
