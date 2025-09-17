"""Trait algorithms (PP-105; PRD 5.1, FR-06).

Algorithms are deterministic and versioned: ``ALGORITHMS_VERSION`` changes
only when a formula changes, and every trait row records it. Physical units
are only produced when an approved :class:`ScaleRecord` is supplied
(PRD 12.1: 未提供或未批准尺度时仅输出像素单位并明确标注).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

ALGORITHMS_VERSION = "1.0.0"

#: Traits produced from segmentation masks (PRD 5.1 first batch).
SEGMENTATION_TRAITS: tuple[str, ...] = (
    "leaf_count",
    "average_leaf_area",
    "projected_leaf_area",
    "plant_diameter",
    "plant_perimeter",
    "compactness",
    "solidity",
)


@dataclass(frozen=True)
class MaskTraits:
    """Raw pixel-space measurements of one mask."""

    leaf_count: int
    average_leaf_area: float
    projected_leaf_area: float
    plant_diameter: float
    plant_perimeter: float
    compactness: float
    solidity: float
    empty: bool


def measure_mask(mask: np.ndarray, *, min_leaf_area: int = 20) -> MaskTraits:
    """Measure one binary mask (uint8, {0,1}) deterministically."""
    binary = (mask > 0).astype(np.uint8)
    _count, labels = cv2.connectedComponents(binary, connectivity=8)

    areas = np.bincount(labels.ravel())[1:]  # skip background
    big_areas = areas[areas >= min_leaf_area]
    leaf_count = len(big_areas)
    projected = float(big_areas.sum()) if leaf_count else 0.0
    average = float(big_areas.mean()) if leaf_count else 0.0

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return MaskTraits(
            leaf_count=0,
            average_leaf_area=0.0,
            projected_leaf_area=0.0,
            plant_diameter=0.0,
            plant_perimeter=0.0,
            compactness=0.0,
            solidity=0.0,
            empty=True,
        )
    union = np.zeros_like(binary)
    perimeter = 0.0
    hull_area = 0.0
    max_extent = 0.0
    for contour in contours:
        perimeter += float(cv2.arcLength(contour, True))
        _x, _y, w, h = cv2.boundingRect(contour)
        max_extent = max(max_extent, float(w), float(h))
        cv2.drawContours(union, [contour], -1, 1, -1)
        hull = cv2.convexHull(contour)
        hull_area += float(cv2.contourArea(hull))

    projected_union = float(union.sum())
    compactness = float(4.0 * np.pi * projected_union / (perimeter**2)) if perimeter else 0.0
    solidity = float(projected_union / hull_area) if hull_area else 0.0

    # leaf stats use the union projection; count-based averages from components
    if leaf_count:
        projected = projected_union
        average = projected_union / leaf_count

    return MaskTraits(
        leaf_count=leaf_count,
        average_leaf_area=average,
        projected_leaf_area=projected,
        plant_diameter=max_extent,
        plant_perimeter=perimeter,
        compactness=round(compactness, 6),
        solidity=round(solidity, 6),
        empty=False,
    )


def apply_scale(value: float, scale_value: float, scale_unit: str) -> tuple[float, str]:
    """Convert a pixel-space measurement with an approved scale."""
    unit = f"{scale_unit}^2" if scale_unit.endswith("m") and scale_unit != "m" else scale_unit
    if scale_unit in {"mm", "cm", "m"}:
        unit = f"{scale_unit}^2"
    return value * scale_value, unit
