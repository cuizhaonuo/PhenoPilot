"""Vision domain layer: adapters, compatibility gate and trait algorithms."""

from __future__ import annotations

from phenopilot.domain.vision.adapters import (
    build_adapter,
    synthetic_segment_green_blobs,
)
from phenopilot.domain.vision.gate import (
    CompatibilityVerdictRecord,
    evaluate_compatibility,
)

__all__ = [
    "CompatibilityVerdictRecord",
    "build_adapter",
    "evaluate_compatibility",
    "synthetic_segment_green_blobs",
]
