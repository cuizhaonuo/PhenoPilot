"""Deterministic vision model adapters (PP-104; PRD FR-06).

Adapters turn a :class:`ModelRegistryRecord` into a callable that maps one
image (RGB uint8 array) to a prediction. Two families exist:

- ``synthetic_*``: dependency-light, fully deterministic reference
  implementations used by the built-in registry entries, golden tests and
  the P0 evaluation cases;
- ``torchscript``: loads a scripted module exported by the M2 training
  pipeline (lazy torch import, CPU/GPU device selection).

Every adapter is deterministic for the same input and model version.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from phenopilot.models.registry import ModelRegistryRecord


@dataclass(frozen=True)
class Prediction:
    """One per-image prediction (masks are stored as paths, not arrays)."""

    image: str
    task_type: str
    label: str | None = None
    confidence: float | None = None
    value: float | None = None
    mask: np.ndarray | None = None  # uint8 {0,1}; segmentation only


class VisionAdapter(Protocol):
    """Callable adapter protocol."""

    def predict(self, image: np.ndarray, image_name: str) -> Prediction: ...


def synthetic_segment_green_blobs(image: np.ndarray, parameters: dict[str, Any]) -> np.ndarray:
    """Deterministic green-blob segmentation mask (reference implementation).

    Pixels are mask-positive when the green channel dominates the other
    channels by ``green_margin`` and brightness is above ``min_brightness``.
    Small speckles are removed by the trait stage (min area), not here.
    """
    green_margin = int(parameters.get("green_margin", 15))
    min_brightness = int(parameters.get("min_brightness", 40))
    image = image.astype(np.int16)
    r, g, b = image[..., 0], image[..., 1], image[..., 2]
    mask = (g - np.maximum(r, b) >= green_margin) & (g >= min_brightness)
    result: np.ndarray = np.asarray(mask, dtype=np.uint8)
    return result


def _preprocess(image: np.ndarray, record: ModelRegistryRecord) -> np.ndarray:
    """Apply the declared preprocessing steps in order (deterministic)."""
    for step in record.input_spec.preprocessing:
        if step == "resize_to_min":
            target_w = record.input_spec.min_width
            target_h = record.input_spec.min_height
            if image.shape[1] < target_w or image.shape[0] < target_h:
                image = _resize_nearest(image, target_w, target_h)
        else:
            raise ValueError(f"unsupported preprocessing step: {step!r}")
    result: np.ndarray = np.asarray(image)
    return result


def _resize_nearest(image: np.ndarray, width: int, height: int) -> np.ndarray:
    try:
        import cv2

        return np.asarray(cv2.resize(image, (width, height), interpolation=cv2.INTER_NEAREST))
    except ImportError:  # pragma: no cover - cv2 is in the vision extra
        ys = np.linspace(0, image.shape[0] - 1, height).astype(int)
        xs = np.linspace(0, image.shape[1] - 1, width).astype(int)
        return np.asarray(image[np.ix_(ys, xs)])


def _classification_prototype_predict(image: np.ndarray, record: ModelRegistryRecord) -> Prediction:
    """Nearest-hue-prototype classifier (deterministic reference)."""
    prototypes = record.parameters.get("class_prototype_hue", {})
    import cv2

    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    hue = float(np.median(hsv[..., 0].astype(np.float32)))
    scores = {label: _hue_distance(hue, float(center)) for label, center in prototypes.items()}
    best = min(scores, key=lambda label: (scores[label], label))
    return Prediction(
        image="",  # filled by the caller
        task_type="classification",
        label=best,
        confidence=round(1.0 - scores[best] / 180.0, 4),
    )


def _hue_distance(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _regression_linear_predict(image: np.ndarray, record: ModelRegistryRecord) -> Prediction:
    """Fixed linear model on downsampled channel means (deterministic)."""
    coefficients = record.parameters.get("linear_coefficients", {})
    means = image.reshape(-1, image.shape[-1]).mean(axis=0)
    features = {
        "mean_r": float(means[0]),
        "mean_g": float(means[1]),
        "mean_b": float(means[2]),
    }
    value = float(coefficients.get("intercept", 0.0))
    for name, coefficient in coefficients.items():
        if name == "intercept":
            continue
        value += float(coefficient) * features.get(name, 0.0)
    return Prediction(image="", task_type="regression", value=round(value, 4))


def build_adapter(record: ModelRegistryRecord) -> Callable[[np.ndarray, str], Prediction]:
    """Build the per-image prediction callable declared by the record."""

    def predict(image: np.ndarray, image_name: str) -> Prediction:
        image = _preprocess(image, record)
        if record.implementation == "synthetic_green_blobs":
            mask = synthetic_segment_green_blobs(image, record.parameters)
            return Prediction(image=image_name, task_type=record.task_type, mask=mask)
        if record.implementation == "synthetic_class_prototype":
            prediction = _classification_prototype_predict(image, record)
            return Prediction(
                image=image_name,
                task_type=prediction.task_type,
                label=prediction.label,
                confidence=prediction.confidence,
            )
        if record.implementation == "synthetic_linear_regression":
            prediction = _regression_linear_predict(image, record)
            return Prediction(
                image=image_name,
                task_type=prediction.task_type,
                value=prediction.value,
            )
        if record.implementation == "torchscript":
            return _torchscript_predict(image, record, image_name)
        raise ValueError(f"unknown model implementation: {record.implementation!r}")

    return predict


def _torchscript_predict(
    image: np.ndarray, record: ModelRegistryRecord, image_name: str
) -> Prediction:
    """Run a scripted torch module; weights are resolved via the registry."""
    import torch  # lazy: only the vision extra has it

    if record.weight_path is None:
        raise ValueError("torchscript model is missing weight_path")
    module: Any = torch.jit.load(record.weight_path, map_location="cpu")  # type: ignore[no-untyped-call]
    module.eval()
    tensor = torch.from_numpy(image.astype(np.float32) / 255.0)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0)  # HWC -> CHW -> NCHW
    with torch.no_grad():
        output = module(tensor)
    if record.task_type == "classification":
        probabilities = torch.softmax(output, dim=1)[0]
        index = int(probabilities.argmax())
        return Prediction(
            image=image_name,
            task_type="classification",
            label=record.class_labels[index],
            confidence=round(float(probabilities[index]), 4),
        )
    if record.task_type == "regression":
        return Prediction(
            image=image_name,
            task_type="regression",
            value=round(float(output.reshape(-1)[0]), 4),
        )
    # segmentation: expect per-pixel logits (1, C, H, W)
    mask = output.argmax(dim=1)[0].numpy().astype(np.uint8)
    return Prediction(image=image_name, task_type="segmentation", mask=mask)
