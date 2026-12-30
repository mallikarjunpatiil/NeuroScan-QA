"""ONNX Runtime CPU inference engine for NeuroScan QA.

[REQ-INF-01] Load ONNX model via onnxruntime (CPUExecutionProvider) with cached
session support and fail-safe handling if models/model_fp16.onnx is absent.
[REQ-INF-02] Read input/output tensor names and dtypes dynamically from session.
[REQ-INF-03] Apply sigmoid and configurable threshold (default 0.5) to output
(1, 3, 128, 128, 128) channels: 0=TC, 1=WT, 2=ET.
[REQ-INF-04] Optional Test-Time Augmentation (flip averaging) producing a
per-voxel uncertainty map from variance across passes.
[REQ-INF-05] Record model SHA-256 hash, version, runtime version, threshold,
and inference latency in ms.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import onnxruntime as ort

from pipeline.constants import (
    DEFAULT_MODEL_PATH,
    DEFAULT_THRESHOLD,
    DUMMY_LABEL,
    MODEL_VERSION,
    ONNX_CHANNEL_MAP,
)
from pipeline.preprocess import resolve_numpy_dtype


class ModelNotFoundError(FileNotFoundError):
    """Raised gracefully when models/model_fp16.onnx is missing."""


@dataclass
class LoadedModel:
    """Container for an ONNX Runtime session and its dynamic metadata."""

    session: ort.InferenceSession
    model_path: str
    model_hash: str
    model_version: str
    runtime_version: str
    input_name: str
    input_type: str
    output_name: str
    is_dummy: bool = False


@dataclass
class InferenceResult:
    """Outputs and provenance metadata from a segmentation inference run."""

    probs_128: dict[str, np.ndarray]  # {"WT": (128,128,128), "TC": ..., "ET": ...}
    binary_128: dict[str, np.ndarray]  # thresholded bool masks in 128^3 RAS crop
    uncertainty_128: np.ndarray | None  # per-voxel variance across TTA passes
    model_hash: str
    model_version: str
    runtime_version: str
    threshold: float
    tta_enabled: bool
    tta_passes: int
    inference_time_ms: float
    is_dummy: bool
    input_name: str
    input_type: str
    output_name: str


def _stable_sigmoid(logits: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid over float32 logits."""
    x = np.clip(logits.astype(np.float32), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def load_onnx_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> LoadedModel:
    """Load an ONNX model from disk into a CPU ExecutionProvider session."""
    path = Path(model_path)
    if not path.is_file():
        raise ModelNotFoundError(
            f"ONNX model file not found at '{path}'. "
            "Supply 'models/model_fp16.onnx' (SegResNet FP16) to run real inference, "
            "or explicitly enable Dummy Test Mode for pipeline verification."
        )

    model_bytes = path.read_bytes()
    model_hash = hashlib.sha256(model_bytes).hexdigest()

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.inter_op_num_threads = 1
    # Use half the logical CPUs (capped at 6) to avoid HT/E-core contention on 3D Conv
    opts.intra_op_num_threads = min(6, max(1, (os.cpu_count() or 4) // 2))
    session = ort.InferenceSession(
        model_bytes,
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )

    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if not inputs or not outputs:
        raise RuntimeError("ONNX model must define at least one input and one output tensor.")

    return LoadedModel(
        session=session,
        model_path=str(path),
        model_hash=model_hash,
        model_version=MODEL_VERSION,
        runtime_version=ort.__version__,
        input_name=inputs[0].name,
        input_type=inputs[0].type,
        output_name=outputs[0].name,
        is_dummy=False,
    )


def create_dummy_onnx_model_bytes() -> bytes:
    """Build a tiny valid FP16 ONNX model with (1,4,128,128,128)->(1,3,128,128,128).

    FOR TESTING AND DEMO ONLY when models/model_fp16.onnx is absent.
    Uses a single 1x1x1 Conv3d in float16 so synthetic hyperintense lesions in
    FLAIR/T2/T1ce activate the three output channels deterministically without
    requiring torch or MONAI.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    # Weights shape: (out_C=3, in_C=4, kD=1, kH=1, kW=1)
    # Channel order in: (T1, T1ce, T2, FLAIR)
    # Channel order out: 0=TC, 1=WT, 2=ET
    w = np.array(
        [
            [0.10, 0.90, 0.20, 0.40],   # TC responds strongly to T1ce + FLAIR
            [0.05, 0.35, 0.55, 0.95],   # WT responds broadly to FLAIR + T2
            [0.05, 1.15, 0.05, 0.15],   # ET responds strongly to T1ce enhancement
        ],
        dtype=np.float16,
    ).reshape(3, 4, 1, 1, 1)
    b = np.array([-1.6, -1.3, -2.0], dtype=np.float16)

    weight_init = numpy_helper.from_array(w, name="conv_w")
    bias_init = numpy_helper.from_array(b, name="conv_b")

    conv_node = helper.make_node(
        "Conv",
        inputs=["input", "conv_w", "conv_b"],
        outputs=["logits"],
        kernel_shape=[1, 1, 1],
        pads=[0, 0, 0, 0, 0, 0],
        strides=[1, 1, 1],
    )

    graph = helper.make_graph(
        nodes=[conv_node],
        name="DummySegResNetFP16",
        inputs=[
            helper.make_tensor_value_info(
                "input", TensorProto.FLOAT16, [1, 4, 128, 128, 128]
            )
        ],
        outputs=[
            helper.make_tensor_value_info(
                "logits", TensorProto.FLOAT16, [1, 3, 128, 128, 128]
            )
        ],
        initializer=[weight_init, bias_init],
    )

    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 13)],
        ir_version=8,
    )
    onnx.checker.check_model(model)
    return model.SerializeToString()


def load_dummy_onnx_model() -> LoadedModel:
    """Create and load an in-memory dummy FP16 ONNX session (FOR TESTING ONLY)."""
    model_bytes = create_dummy_onnx_model_bytes()
    model_hash = hashlib.sha256(model_bytes).hexdigest()
    session = ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    return LoadedModel(
        session=session,
        model_path="<in-memory-dummy>",
        model_hash=model_hash,
        model_version=f"{MODEL_VERSION} [{DUMMY_LABEL}]",
        runtime_version=ort.__version__,
        input_name=inputs[0].name,
        input_type=inputs[0].type,
        output_name=outputs[0].name,
        is_dummy=True,
    )


def _run_single_pass(loaded: LoadedModel, tensor: np.ndarray) -> np.ndarray:
    """Run one forward pass and return sigmoid probabilities (3, 128, 128, 128)."""
    expected_dtype = resolve_numpy_dtype(loaded.input_type)
    inp = np.ascontiguousarray(tensor, dtype=expected_dtype)
    outputs = loaded.session.run([loaded.output_name], {loaded.input_name: inp})
    logits = np.asarray(outputs[0])
    if logits.ndim != 5 or logits.shape[0] != 1 or logits.shape[1] != 3:
        raise ValueError(
            f"Unexpected ONNX output shape {logits.shape}; expected (1, 3, 128, 128, 128)."
        )
    return _stable_sigmoid(logits[0])


def run_inference(
    loaded: LoadedModel,
    input_tensor: np.ndarray,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    tta: bool = False,
) -> InferenceResult:
    """Execute ONNX segmentation inference with optional flip-averaging TTA."""
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"Threshold must be strictly between 0 and 1, got {threshold}.")
    if input_tensor.shape != (1, 4, 128, 128, 128):
        raise ValueError(
            f"Expected input tensor shape (1, 4, 128, 128, 128), got {input_tensor.shape}."
        )

    t0 = time.perf_counter()
    if not tta:
        mean_probs = _run_single_pass(loaded, input_tensor)
        uncertainty: np.ndarray | None = None
        tta_passes = 1
    else:
        # 4-pass flip averaging: identity + 3 single spatial axis flips
        flip_axes_list: list[tuple[int, ...]] = [(), (2,), (3,), (4,)]
        pass_probs: list[np.ndarray] = []
        for axes in flip_axes_list:
            aug_inp = np.flip(input_tensor, axis=axes) if axes else input_tensor
            probs_aug = _run_single_pass(loaded, aug_inp)
            if axes:
                # Spatial axes in (3, 128, 128, 128) are shifted by -1 vs (1, 4, 128, 128, 128)
                spatial_axes = tuple(ax - 1 for ax in axes)
                probs_unflipped = np.flip(probs_aug, axis=spatial_axes)
            else:
                probs_unflipped = probs_aug
            pass_probs.append(probs_unflipped)

        stacked = np.stack(pass_probs, axis=0)  # (4, 3, 128, 128, 128)
        mean_probs = np.mean(stacked, axis=0)
        # Per-voxel uncertainty = mean variance across the 3 BraTS output channels
        uncertainty = np.mean(np.var(stacked, axis=0), axis=0).astype(np.float32)
        tta_passes = len(flip_axes_list)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    probs_dict = {
        region: np.ascontiguousarray(mean_probs[ch_idx], dtype=np.float32)
        for region, ch_idx in ONNX_CHANNEL_MAP.items()
    }
    binary_dict = {
        region: (prob >= threshold)
        for region, prob in probs_dict.items()
    }

    return InferenceResult(
        probs_128=probs_dict,
        binary_128=binary_dict,
        uncertainty_128=uncertainty,
        model_hash=loaded.model_hash,
        model_version=loaded.model_version,
        runtime_version=loaded.runtime_version,
        threshold=float(threshold),
        tta_enabled=bool(tta),
        tta_passes=tta_passes,
        inference_time_ms=float(elapsed_ms),
        is_dummy=loaded.is_dummy,
        input_name=loaded.input_name,
        input_type=loaded.input_type,
        output_name=loaded.output_name,
    )


def get_model_summary_metadata(loaded: LoadedModel) -> dict[str, Any]:
    """Return serializable metadata dictionary for UI/audit/report."""
    return {
        "model_path": loaded.model_path,
        "model_hash": loaded.model_hash,
        "model_version": loaded.model_version,
        "runtime_version": loaded.runtime_version,
        "input_name": loaded.input_name,
        "input_type": loaded.input_type,
        "output_name": loaded.output_name,
        "is_dummy": loaded.is_dummy,
    }
