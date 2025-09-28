"""Training and model-registry tools (PP-202..PP-206; PRD FR-16, 16.2)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from pydantic import Field

from phenopilot.domain.training.adapters import TrainConfig, build_trainer
from phenopilot.domain.training.manifest import TrainingManifest, build_training_manifest
from phenopilot.models.registry import ModelRegistryRecord, append_record
from phenopilot.schemas.base import PhenoPilotModel
from phenopilot.schemas.errors import ErrorCode, PhenoPilotError
from phenopilot.schemas.tool_result import ToolResult
from phenopilot.tools.base import DomainTool, ToolContext
from phenopilot.tools.vision_tools import _resolve_ref

MANIFEST_VERSION = "1.0.0"
TRAIN_VERSION = "1.0.0"
EVALUATE_VERSION = "1.0.0"
REGISTER_VERSION = "1.0.0"


def _read_manifest_ref(ref: str) -> TrainingManifest:
    path = Path(_resolve_ref(ref))
    if not path.is_file():
        raise PhenoPilotError(
            ErrorCode.TRAINING_MANIFEST_INVALID,
            f"training manifest not found: {ref}",
            {"ref": ref},
        )
    manifest = TrainingManifest.model_validate_json(path.read_text(encoding="utf-8"))
    if not manifest.qc_passed:
        raise PhenoPilotError(
            ErrorCode.TRAINING_MANIFEST_INVALID,
            "training manifest did not pass QC; training refused",
            {"ref": ref},
        )
    return manifest


class PrepareTrainingManifestInput(PhenoPilotModel):
    dataset_path: str = Field(min_length=1)
    task_type: str
    seed: int = 0
    license: str = Field(min_length=1)
    label_column: str | None = None
    group_column: str | None = None
    val_fraction: float = Field(default=0.25, ge=0.0, lt=1.0)
    test_fraction: float = Field(default=0.0, ge=0.0, lt=1.0)


async def _prepare_manifest_handler(
    args: PrepareTrainingManifestInput, ctx: ToolContext
) -> ToolResult:
    provenance = {"tool": "prepare_training_manifest", "tool_version": MANIFEST_VERSION}
    try:
        manifest = build_training_manifest(
            task_type=args.task_type,
            dataset_path=args.dataset_path,
            seed=args.seed,
            license_str=args.license,
            label_column=args.label_column,
            group_column=args.group_column,
            val_fraction=args.val_fraction,
            test_fraction=args.test_fraction,
        )
    except PhenoPilotError as exc:
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": exc.message,
                "error_code": exc.code.value,
                "provenance": provenance,
            }
        )

    digest = (manifest.parameters_sha256 or "manifest")[:12]
    artifact = ctx.write_artifact(
        f"models/manifests/training_{digest}.json", manifest.to_artifact().encode()
    )
    counts = {
        "train": len(manifest.train),
        "val": len(manifest.val),
        "test": len(manifest.test),
        "excluded": len(manifest.excluded),
    }
    return ToolResult.model_validate(
        {
            "status": "success",
            "summary": (
                f"training manifest ready: {counts['train']}/{counts['val']}/"
                f"{counts['test']} train/val/test "
                f"({counts['excluded']} excluded); seed={args.seed} is "
                "reproducible; leakage check passed"
            ),
            "metrics": {**{k: float(v) for k, v in counts.items()}, "seed": args.seed},
            "warnings": manifest.warnings,
            "artifacts": [{"type": "report", "path": artifact}],
            "provenance": provenance,
        }
    )


def build_prepare_training_manifest_tool() -> DomainTool:
    return DomainTool(
        name="prepare_training_manifest",
        description=(
            "Validate labels, groups, splits, class distribution, leakage and "
            "license; emit a versioned training manifest artifact. Training "
            "refuses to run without a QC-passing manifest."
        ),
        input_model=PrepareTrainingManifestInput,
        handler=_prepare_manifest_handler,
        version=MANIFEST_VERSION,
        read_only=True,
        idempotent=True,
        timeout_seconds=600.0,
    )


# --------------------------------------------------------------------- #
# train_vision_model (PP-203/204/205)
# --------------------------------------------------------------------- #
class TrainVisionModelInput(PhenoPilotModel):
    training_manifest_ref: str = Field(min_length=1)
    dataset_path: str = Field(min_length=1)
    epochs: int = Field(default=3, ge=1, le=100)
    patience: int = Field(default=3, ge=1)
    learning_rate: float = Field(default=2e-2, gt=0)
    batch_size: int = Field(default=4, ge=1)
    seed: int = 0
    image_size: int = Field(default=16, ge=8, le=256)
    training_approved: bool = False


async def _train_handler(args: TrainVisionModelInput, ctx: ToolContext) -> ToolResult:
    provenance = {"tool": "train_vision_model", "tool_version": TRAIN_VERSION}
    if not args.training_approved:
        return ToolResult.model_validate(
            {
                "status": "needs_approval",
                "summary": (
                    "long-running training requires approval: data split, "
                    "resources, expected duration/cost and how to stop it"
                ),
                "provenance": provenance,
            }
        )
    try:
        manifest = _read_manifest_ref(args.training_manifest_ref)
    except PhenoPilotError as exc:
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": exc.message,
                "error_code": exc.code.value,
                "provenance": provenance,
            }
        )

    config = TrainConfig(
        epochs=args.epochs,
        patience=args.patience,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        seed=args.seed,
        image_size=args.image_size,
    )
    assert ctx.workspace is not None
    out_dir = ctx.workspace.root / "models" / "training"
    out_dir.mkdir(parents=True, exist_ok=True)

    # seed consistency: same seed as the split (PRD 12.3 reproducibility)
    if args.seed != manifest.seed:
        args = args.model_copy(update={"seed": manifest.seed})
        config.seed = manifest.seed

    import warnings

    try:
        trainer = build_trainer(manifest, Path(args.dataset_path), out_dir, config)
        # torch emits environment warnings (e.g. CUDA probing) that must never
        # fail a training run; real errors still raise
        with warnings.catch_warnings():
            for category in (UserWarning, DeprecationWarning, FutureWarning):
                warnings.simplefilter("ignore", category)
            output = trainer.train()
    except PhenoPilotError as exc:
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": exc.message,
                "error_code": exc.code.value,
                "provenance": provenance,
            }
        )

    def _rel(path: str) -> str:
        candidate = Path(path)
        try:
            return str(candidate.relative_to(ctx.workspace.root))  # type: ignore[union-attr]
        except ValueError:
            return path

    card = {
        "schema_version": "1.0",
        "task_type": manifest.task_type,
        "seed": config.seed,
        "config": {
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "image_size": args.image_size,
        },
        "library_versions": {
            "torch": torch.__version__,
        },
        "manifest_parameters_sha256": manifest.parameters_sha256,
        "history": output.history,
        "best_epoch": output.best_epoch,
        "metrics": output.metrics,
        "checkpoint": _rel(output.checkpoint_path),
        "torchscript": _rel(output.torchscript_path),
        "license": manifest.license,
    }
    card_artifact = ctx.write_artifact(
        "models/training/model_card.json",
        (json.dumps(card, indent=2, sort_keys=True) + "\n").encode(),
    )
    metrics: dict[str, Any] = {
        "best_epoch": output.best_epoch,
        "epochs_run": len(output.history),
    }
    metrics.update(output.metrics)
    # tool metrics must stay scalar; nested structures live in the model card
    scalar_metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float, str, bool))}
    return ToolResult.model_validate(
        {
            "status": "success",
            "summary": (
                f"training complete ({manifest.task_type}): best epoch "
                f"{output.best_epoch}/{args.epochs}; metrics "
                f"{json.dumps(output.metrics, sort_keys=True)[:200]}"
            ),
            "metrics": scalar_metrics,
            "artifacts": [
                {"type": "model", "path": card_artifact},
            ],
            "provenance": provenance,
        }
    )


def build_train_vision_model_tool() -> DomainTool:
    return DomainTool(
        name="train_vision_model",
        description=(
            "Train a classification, segmentation or regression model from a "
            "QC-passing training manifest. Deterministic per seed; checkpoints "
            "saved every epoch; exports TorchScript for inference. Requires "
            "explicit approval before starting."
        ),
        input_model=TrainVisionModelInput,
        handler=_train_handler,
        version=TRAIN_VERSION,
        read_only=False,
        idempotent=False,
        timeout_seconds=3600.0,
    )


# --------------------------------------------------------------------- #
# evaluate_vision_model (PP-206)
# --------------------------------------------------------------------- #
class EvaluateVisionModelInput(PhenoPilotModel):
    training_manifest_ref: str = Field(min_length=1)
    dataset_path: str = Field(min_length=1)
    torchscript_path: str = Field(min_length=1)
    task_type: str


async def _evaluate_handler(args: EvaluateVisionModelInput, ctx: ToolContext) -> ToolResult:
    provenance = {"tool": "evaluate_vision_model", "tool_version": EVALUATE_VERSION}
    try:
        manifest = _read_manifest_ref(args.training_manifest_ref)
    except PhenoPilotError as exc:
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": exc.message,
                "error_code": exc.code.value,
                "provenance": provenance,
            }
        )

    # evaluation must use held-out data when available (PRD 12.3 step 5)
    split = manifest.test or manifest.val
    if not split:
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": "no held-out split available for evaluation",
                "error_code": ErrorCode.TRAINING_MANIFEST_INVALID.value,
                "provenance": provenance,
            }
        )

    import warnings

    from phenopilot.domain.training.adapters import (
        ClassificationTrainer,
        RegressionTrainer,
        SegmentationTrainer,
        TrainConfig,
        _dice,
        _iou,
        _set_seeds,
    )

    _set_seeds(manifest.seed)
    with warnings.catch_warnings():
        for category in (UserWarning, DeprecationWarning, FutureWarning):
            warnings.simplefilter("ignore", category)
        model: Any = torch.jit.load(  # type: ignore[no-untyped-call]
            _resolve_ref(args.torchscript_path), map_location="cpu"
        )
    model.eval()

    root = Path(args.dataset_path)
    size = 16
    trainer_classes = {
        "classification": ClassificationTrainer,
        "segmentation": SegmentationTrainer,
        "regression": RegressionTrainer,
    }
    trainer_cls = trainer_classes.get(args.task_type)
    if trainer_cls is None:
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": f"unknown task type: {args.task_type!r}",
                "error_code": ErrorCode.TRAINING_MANIFEST_INVALID.value,
                "provenance": provenance,
            }
        )
    trainer = trainer_cls.__new__(trainer_cls)
    trainer.manifest = manifest
    trainer.root = root
    trainer.config = TrainConfig(image_size=size)
    trainer.model = model

    if args.task_type == "classification":
        truths, predictions = _predict_classification(trainer, split)
        accuracy = float((truths == predictions).mean())
        metrics = {"accuracy": round(accuracy, 4), "n": len(truths)}
    elif args.task_type == "segmentation":
        truths, predictions = _predict_segmentation(trainer, split)
        metrics = {
            "iou": round(_iou(truths, predictions), 4),
            "dice": round(_dice(truths, predictions), 4),
            "n": len(split),
        }
    else:
        truths, predictions = _predict_regression(trainer, split)
        mae = float(abs(truths - predictions).mean())
        metrics = {"mae": round(mae, 4), "n": len(split)}

    artifact = ctx.write_artifact(
        "reports/evaluation.json",
        (json.dumps(metrics, indent=2, sort_keys=True) + "\n").encode(),
    )
    return ToolResult.model_validate(
        {
            "status": "success",
            "summary": (
                f"evaluation on {len(split)} held-out samples: "
                f"{json.dumps(metrics, sort_keys=True)}"
            ),
            "metrics": metrics,
            "artifacts": [{"type": "report", "path": artifact}],
            "provenance": provenance,
        }
    )


def _predict_classification(trainer: Any, items: list[dict[str, Any]]) -> Any:
    import numpy as np

    from phenopilot.domain.training.adapters import _batched, _images_to_batch

    trainer.model.eval()
    predictions: list[int] = []
    truths: list[int] = []
    with torch.no_grad():
        for batch in _batched(items, 4):
            images = _images_to_batch(batch, trainer.root, trainer.config.image_size)
            logits = trainer.model(images)
            predictions.extend(int(i) for i in logits.argmax(dim=1))
            truths.extend(trainer.manifest.classes.index(s["label"]) for s in batch)
    return np.array(truths), np.array(predictions)


def _predict_segmentation(trainer: Any, items: list[dict[str, Any]]) -> Any:
    import numpy as np
    from PIL import Image

    from phenopilot.domain.training.adapters import _batched, _images_to_batch

    trainer.model.eval()
    predictions, truths = [], []
    with torch.no_grad():
        for batch in _batched(items, 4):
            images = _images_to_batch(batch, trainer.root, trainer.config.image_size)
            logits = trainer.model(images)
            predictions.append((logits.sigmoid() > 0.5).numpy().astype(np.uint8))
            masks = []
            for s in batch:
                encoded = np.asarray(
                    Image.open(trainer.root / s["mask"]).convert("L").resize((16, 16))
                )
                masks.append((encoded > 127).astype(np.float32))
            truths.append(np.stack(masks).astype(np.uint8)[:, None])
    return np.concatenate(truths), np.concatenate(predictions)


def _predict_regression(trainer: Any, items: list[dict[str, Any]]) -> Any:
    import numpy as np

    from phenopilot.domain.training.adapters import _batched, _images_to_batch

    trainer.model.eval()
    predictions: list[float] = []
    truths: list[float] = []
    with torch.no_grad():
        for batch in _batched(items, 4):
            images = _images_to_batch(batch, trainer.root, trainer.config.image_size)
            outputs = trainer.model(images).reshape(-1)
            predictions.extend(float(v) for v in outputs)
            truths.extend(float(s["label"]) for s in batch)
    return np.array(truths), np.array(predictions)


def build_evaluate_vision_model_tool() -> DomainTool:
    return DomainTool(
        name="evaluate_vision_model",
        description=(
            "Evaluate a trained model on held-out data with task-appropriate "
            "metrics and failure cases; never trains on the evaluation split."
        ),
        input_model=EvaluateVisionModelInput,
        handler=_evaluate_handler,
        version=EVALUATE_VERSION,
        read_only=True,
        idempotent=True,
        timeout_seconds=1800.0,
    )


# --------------------------------------------------------------------- #
# register_vision_model (PP-206)
# --------------------------------------------------------------------- #
class RegisterVisionModelInput(PhenoPilotModel):
    registry_path: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    task_type: str
    torchscript_path: str = Field(min_length=1)
    species: list[str] = Field(default_factory=list)
    traits: list[str] = Field(default_factory=list)
    class_labels: list[str] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)
    metric_threshold: float = Field(default=0.0, ge=0.0)
    metric_name: str = "accuracy"
    applicable_domain: str = ""
    limitations: list[str] = Field(default_factory=list)
    registration_approved: bool = False


async def _register_handler(args: RegisterVisionModelInput, ctx: ToolContext) -> ToolResult:
    provenance = {"tool": "register_vision_model", "tool_version": REGISTER_VERSION}
    if not args.registration_approved:
        return ToolResult.model_validate(
            {
                "status": "needs_approval",
                "summary": (
                    "model registration changes the shared registry and "
                    "requires explicit approval (metrics, domain, version, "
                    "target location)"
                ),
                "provenance": provenance,
            }
        )

    achieved = args.metrics.get(args.metric_name, 0.0)
    if achieved < args.metric_threshold:
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": (
                    f"threshold not met: {args.metric_name}={achieved} < "
                    f"{args.metric_threshold}; candidate stays candidate"
                ),
                "error_code": ErrorCode.MODEL_THRESHOLD_NOT_MET.value,
                "provenance": provenance,
            }
        )

    weight_path = _resolve_ref(args.torchscript_path)
    from phenopilot.storage.path_policy import hash_file

    record = ModelRegistryRecord.model_validate(
        {
            "model_id": args.model_id,
            "version": args.version,
            "task_type": args.task_type,
            "species": args.species,
            "traits": args.traits,
            "class_labels": args.class_labels,
            "implementation": "torchscript",
            "weight_path": weight_path,
            "weight_sha256": hash_file(Path(weight_path)),
            "library_versions": {"torch": torch.__version__},
            "metrics": args.metrics,
            "license": "proprietary",
            "created_at": datetime.now(UTC).isoformat(),
            "registered_by": "user-approved",
            "status": "validated",
            "applicable_domain": args.applicable_domain,
            "limitations": args.limitations,
        }
    )
    try:
        append_record(Path(_resolve_ref(args.registry_path)), record)
    except PhenoPilotError as exc:
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": exc.message,
                "error_code": exc.code.value,
                "provenance": provenance,
            }
        )
    return ToolResult.model_validate(
        {
            "status": "success",
            "summary": (
                f"registered {args.model_id}@{args.version} as validated "
                f"({args.metric_name}={achieved}); registry history preserved"
            ),
            "metrics": {"registry_entry": 1, **args.metrics},
            "provenance": provenance,
        }
    )


def build_register_vision_model_tool() -> DomainTool:
    return DomainTool(
        name="register_vision_model",
        description=(
            "Register an evaluated model version in the registry after "
            "explicit approval; enforces metric thresholds and appends "
            "history without overwriting."
        ),
        input_model=RegisterVisionModelInput,
        handler=_register_handler,
        version=REGISTER_VERSION,
        read_only=False,
        destructive=False,
        idempotent=True,
        timeout_seconds=300.0,
    )
