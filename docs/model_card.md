# Model Card — NeuroScan QA Segmentation Model

> **Status:** Research prototype. Not a medical device. Not for clinical use.  
> **Alignment:** Structured to align with **FDA Good Machine Learning Practice (GMLP)** principles and **CLAIM** (Checklist for Artificial Intelligence in Medical Imaging).

## 1. Model Details
- **Model Name:** SegResNet (MONAI), exported to ONNX FP16 (`models/model_fp16.onnx`)
- **Model Version:** `SegResNet-BraTS2020-FP16-v1.0`
- **Runtime Engine:** ONNX Runtime (`CPUExecutionProvider`, no PyTorch or MONAI runtime dependency)
- **Input Tensor:** `(1, 4, 128, 128, 128)` (`float16`), canonical RAS orientation, centred 128³ crop/pad, z-score normalized over non-zero voxels only; channel order `(T1, T1ce, T2, FLAIR)`
- **Output Tensor:** `(1, 3, 128, 128, 128)` (`float16` logits -> sigmoid), channels: `0 = Tumor Core (TC)`, `1 = Whole Tumor (WT)`, `2 = Enhancing Tumor (ET)`

## 2. Intended Use & Target Population
- **Intended Use:** Educational and research demonstration of MRI quality assessment, display enhancement, and automated BraTS-style tumor subregion segmentation.
- **Intended Users:** Students, researchers, and radiology reviewers evaluating AI outputs.
- **Intended Training Population:** Pre-operative adult glioma multi-institutional MRI cases represented in the **BraTS 2020** dataset (skull-stripped, co-registered to SRI24 1 mm³ template).
- **Out-of-Scope / Not Intended For:** Clinical diagnosis, surgical/radiotherapy planning, triage, pediatric brain tumors, non-glioma lesions, post-operative resection cavities, or non-skull-stripped raw DICOMs.

## 3. Training Data & Split
- **Dataset:** BraTS 2020 Training Set (**369** multi-parametric MRI volumes: T1, T1ce, T2, FLAIR)
- **Split:** **295** training / **18** validation / **56** held-out test volumes

## 4. Reported Performance Metrics
> **Important Provenance Note:** The Dice scores below are **as reported by the project team, from the pretrained model's test set, not re-validated here**.

| BraTS Subregion | Reported Test Dice |
| --- | --- |
| Whole Tumor (WT) | 0.874 |
| Tumor Core (TC) | 0.775 |
| Enhancing Tumor (ET) | 0.719 |
| **Mean Dice** | **0.789** |

## 5. Known Failure Modes & Limitations
1. **Pretrained Weights Only:** Uses a pretrained model without site-specific fine-tuning or prospective calibration.
2. **Small Local Benchmark:** Evaluated locally on a small benchmark of **10 healthy** and **10 pathological** volumes, with **8 of 10 pathological cases detected**.
3. **Small or Atypical Tumors:** Small enhancing foci, non-enhancing low-grade gliomas, or atypical lesion locations near the cortex/skull base may be missed (false negatives) or clipped if brain extent exceeds the `128 × 128 × 128` crop.
4. **Domain Shift / Population Differences:** Clinical populations, scanner vendors, field strengths, slice thicknesses (>3 mm), or acquisition protocols differing from BraTS 2020 can degrade accuracy.
5. **No Multi-Center Clinical Validation:** Has not undergone multi-center prospective clinical validation or regulatory clearance.
6. **Missing Modalities:** Zero-filling missing channels (especially T1ce for ET or FLAIR for WT) reduces segmentation confidence.
7. **Dummy Fallback Mode:** When `models/model_fp16.onnx` is absent and Dummy Test Mode is enabled, outputs are synthetic (`DUMMY, FOR TESTING ONLY`) and carry zero diagnostic meaning.
