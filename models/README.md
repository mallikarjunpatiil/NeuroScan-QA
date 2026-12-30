# Models Directory

Place your exported ONNX FP16 segmentation model here:

```
models/model_fp16.onnx
```

## Expected Model Contract
- **Input:** `(1, 4, 128, 128, 128)` (`float16`), channel order `(T1, T1ce, T2, FLAIR)` in RAS orientation, z-score normalized over non-zero voxels.
- **Output:** `(1, 3, 128, 128, 128)` (`float16` or `float32` logits), channel order:
  - `0`: Tumor Core (`TC`)
  - `1`: Whole Tumor (`WT`)
  - `2`: Enhancing Tumor (`ET`)

If `models/model_fp16.onnx` is absent, NeuroScan QA fails gracefully with instructions, and optionally allows enabling **Dummy Test Mode (`DUMMY, FOR TESTING ONLY`)** from the sidebar to verify the pipeline end to end.
