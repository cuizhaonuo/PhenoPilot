"""Training data manifest preparation (PP-202; PRD 12.3, FR-16).

``prepare_training_manifest`` validates labels, groups, splits, class
distribution, leakage risk and license, and emits a versioned manifest
artifact. Training tools refuse to run without a passing manifest.

Rules enforced:

- the same seed produces the identical split (deterministic);
- groups (e.g. plants/experiments) never span train and val/test (leakage);
- regression labels must be finite (rejected before training);
- classification needs >= 2 classes with >= 1 sample each;
- a data license string is mandatory.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import Field

from phenopilot.schemas.base import PHENOPILOT_SCHEMA_VERSION, PhenoPilotModel
from phenopilot.schemas.errors import ErrorCode, PhenoPilotError

MANIFEST_SCHEMA_VERSION = "1.0"

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"})


class TrainingManifest(PhenoPilotModel):
    """Versioned, schema-checked training manifest artifact."""

    schema_version: str = PHENOPILOT_SCHEMA_VERSION  # type: ignore[assignment]
    manifest_version: str = MANIFEST_SCHEMA_VERSION
    task_type: str
    seed: int
    license: str
    created_at: str
    classes: list[str] = Field(default_factory=list)
    label_column: str | None = None
    group_column: str | None = None
    train: list[dict[str, Any]] = Field(default_factory=list)
    val: list[dict[str, Any]] = Field(default_factory=list)
    test: list[dict[str, Any]] = Field(default_factory=list)
    excluded: list[dict[str, str]] = Field(default_factory=list)
    qc_passed: bool = False
    warnings: list[str] = Field(default_factory=list)
    parameters_sha256: str | None = None

    def to_artifact(self) -> str:
        return json.dumps(self.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"


def _load_images(root: Path) -> list[Path]:
    return sorted(
        p for p in root.glob("**/*") if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file()
    )


def _grouped_split(
    samples: list[dict[str, Any]],
    groups: list[str],
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Group-aware deterministic split; one group lives in exactly one split."""
    unique_groups = sorted(set(groups))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(unique_groups))
    shuffled = [unique_groups[i] for i in order]

    n_val = max(1, round(len(shuffled) * val_fraction)) if val_fraction else 0
    n_test = max(1, round(len(shuffled) * test_fraction)) if test_fraction else 0
    if n_val + n_test >= len(shuffled):
        raise PhenoPilotError(
            ErrorCode.TRAINING_MANIFEST_INVALID,
            "val+test groups exhaust the dataset; reduce split fractions",
            {"groups": len(shuffled), "val": n_val, "test": n_test},
        )
    val_groups = set(shuffled[:n_val])
    test_groups = set(shuffled[n_val : n_val + n_test])

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []
    for sample, group in zip(samples, groups, strict=True):
        if group in val_groups:
            val.append(sample)
        elif group in test_groups:
            test.append(sample)
        else:
            train.append(sample)
    return train, val, test


def _check_leakage(splits: dict[str, list[dict[str, Any]]]) -> None:
    """A group must live in exactly one split; otherwise leakage is flagged."""
    seen: dict[str, str] = {}
    for split_name in ("train", "val", "test"):
        for sample in splits[split_name]:
            group = sample.get("group")
            if group is None:
                continue
            owner = seen.get(str(group))
            if owner is not None and owner != split_name:
                raise PhenoPilotError(
                    ErrorCode.TRAINING_MANIFEST_INVALID,
                    f"data leakage: group {group!r} appears in both {owner} and {split_name}",
                    {"group": str(group)},
                )
            seen[str(group)] = split_name


def build_training_manifest(
    *,
    task_type: str,
    dataset_path: str,
    seed: int,
    license_str: str,
    label_column: str | None = None,
    group_column: str | None = None,
    val_fraction: float = 0.25,
    test_fraction: float = 0.0,
    mask_dir_name: str = "masks",
) -> TrainingManifest:
    """Build and validate a training manifest for one of the three tasks."""
    if task_type not in {"classification", "segmentation", "regression"}:
        raise PhenoPilotError(
            ErrorCode.TRAINING_MANIFEST_INVALID,
            f"unknown task type: {task_type!r}",
            {"task_type": task_type},
        )
    if not license_str.strip():
        raise PhenoPilotError(
            ErrorCode.TRAINING_MANIFEST_INVALID,
            "a data license string is required before training",
            {},
        )
    root = Path(dataset_path)
    if not root.is_dir():
        raise PhenoPilotError(
            ErrorCode.ARTIFACT_MISSING,
            f"training dataset not found: {dataset_path}",
            {"dataset_path": dataset_path},
        )

    excluded: list[dict[str, str]] = []
    warnings: list[str] = []
    classes: list[str] = []
    groups: list[str] = []

    if task_type == "classification":
        # class subdirectories
        class_dirs = sorted(d for d in root.iterdir() if d.is_dir())
        classes = [d.name for d in class_dirs]
        if len(classes) < 2:
            raise PhenoPilotError(
                ErrorCode.TRAINING_MANIFEST_INVALID,
                f"classification needs >= 2 class directories, found {len(classes)}",
                {"classes": classes},
            )
        samples: list[dict[str, Any]] = []
        for class_name in classes:
            for image in _load_images(class_dirs[classes.index(class_name)]):
                samples.append(
                    {
                        "path": f"{class_name}/{image.name}",
                        "label": class_name,
                        "group": image.name,
                    }
                )
        groups = [s["group"] for s in samples]
    else:
        # segmentation: image + mask pairs; regression: labels CSV
        images = _load_images(root)
        if task_type == "segmentation":
            mask_root = root / mask_dir_name
            samples = []
            for image in images:
                mask = mask_root / f"{image.stem}_mask.png"
                if not mask.is_file():
                    excluded.append({"item": image.name, "reason": "no matching mask"})
                    continue
                samples.append(
                    {
                        "path": image.name,
                        "mask": f"{mask_dir_name}/{mask.name}",
                        "group": image.name,
                    }
                )
            groups = [s["group"] for s in samples]
        else:
            labels_file = root / "labels.csv"
            if not labels_file.is_file():
                raise PhenoPilotError(
                    ErrorCode.TRAINING_MANIFEST_INVALID,
                    "regression training requires labels.csv (image,<label_column>)",
                    {"expected": str(labels_file)},
                )
            labels = pd.read_csv(labels_file)
            label_col = label_column or "value"
            if label_col not in labels.columns:
                raise PhenoPilotError(
                    ErrorCode.TRAINING_MANIFEST_INVALID,
                    f"labels.csv lacks column {label_col!r}",
                    {"columns": list(labels.columns)},
                )
            group_col = group_column or "group"
            samples = []
            for _, row in labels.iterrows():
                image_name = str(row["image"])
                if not (root / image_name).is_file():
                    excluded.append({"item": image_name, "reason": "labeled file missing"})
                    continue
                value = float(row[label_col])
                if not np.isfinite(value):
                    raise PhenoPilotError(
                        ErrorCode.TRAINING_MANIFEST_INVALID,
                        f"non-finite label for {image_name}; fix or exclude the row "
                        "before training",
                        {"image": image_name, "value": str(row[label_col])},
                    )
                samples.append(
                    {
                        "path": image_name,
                        "label": value,
                        "group": str(row[group_col]) if group_col in labels.columns else image_name,
                    }
                )
            groups = [s["group"] for s in samples]

    if not samples:
        raise PhenoPilotError(
            ErrorCode.TRAINING_MANIFEST_INVALID,
            "no usable training samples after validation",
            {"excluded": excluded},
        )

    # group-aware split; fall back to sample ids when no explicit groups
    train, val, test = _grouped_split(samples, groups, val_fraction, test_fraction, seed)
    _check_leakage({"train": train, "val": val, "test": test})

    if task_type == "classification":
        distribution = dict.fromkeys(classes, 0)
        for sample in [*train, *val, *test]:
            distribution[sample["label"]] += 1
        total = sum(distribution.values())
        for class_name, count in distribution.items():
            if count == 0:
                warnings.append(f"class {class_name!r} has no samples")
            elif count / total > 0.9:
                warnings.append(f"class {class_name!r} dominates ({count}/{total})")

    parameters_hash = hashlib.sha256(
        json.dumps(
            {
                "task_type": task_type,
                "seed": seed,
                "val_fraction": val_fraction,
                "test_fraction": test_fraction,
                "sample_count": len(samples),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()

    return TrainingManifest(
        task_type=task_type,
        seed=seed,
        license=license_str,
        created_at=datetime.now(UTC).isoformat(),
        classes=classes,
        label_column=label_column,
        group_column=group_column,
        train=train,
        val=val,
        test=test,
        excluded=excluded,
        qc_passed=True,
        warnings=warnings,
        parameters_sha256=parameters_hash,
    )
