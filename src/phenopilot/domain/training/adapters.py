"""Torch training adapters for classification, segmentation and regression
(PP-203, PP-204, PP-205; PRD FR-16, 4.3).

Design:

- one small, deterministic CNN family (``PhenoCNN``) serves all three tasks;
- seeds fix torch/numpy/random so identical inputs and seeds reproduce
  identical runs on the same hardware;
- a checkpoint (state dict + config) is saved after every epoch, so a
  cancellation preserves an auditable, resumable state;
- the best checkpoint is exported to TorchScript for the inference
  adapter (``implementation="torchscript"``);
- metrics are task-appropriate: accuracy + confusion (classification),
  IoU + Dice (segmentation), MAE/RMSE/R2 + residual diagnostics
  (regression).

All fixtures are tiny (16x16) so tests stay fast on CPU.
"""

from __future__ import annotations

import json
import random
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn

from phenopilot.domain.training.manifest import TrainingManifest


@dataclass
class TrainConfig:
    epochs: int = 3
    patience: int = 3
    learning_rate: float = 2e-2
    batch_size: int = 4
    seed: int = 0
    image_size: int = 16


@dataclass
class TrainOutput:
    metrics: dict[str, Any] = field(default_factory=dict)
    checkpoint_path: str = ""
    torchscript_path: str = ""
    history: list[dict[str, Any]] = field(default_factory=list)
    best_epoch: int = 0


class PhenoCNN(nn.Module):
    """Tiny CNN: shared trunk, task-specific head."""

    def __init__(self, task_type: str, n_classes: int = 2) -> None:
        super().__init__()
        self.task_type = task_type
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1),
            # GroupNorm keeps activations non-degenerate on tiny batches,
            # avoiding dead-ReLU saddles that freeze small-model training
            nn.GroupNorm(4, 8),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 8, 3, padding=1),
            nn.GroupNorm(4, 8),
            nn.ReLU(),
        )
        self.head_conv = nn.Conv2d(8, 1, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        # classification and regression share the linear head; segmentation
        # uses the per-pixel conv head
        self.classifier = nn.Linear(8, n_classes if task_type == "classification" else 1)

    def forward(self, x: Tensor) -> Tensor:
        features = self.features(x)
        if self.task_type == "segmentation":
            logits = self.head_conv(features)
            # restore full input resolution (features were max-pooled)
            return nn.functional.interpolate(logits, size=x.shape[-2:], mode="nearest")
        pooled = self.pool(features).flatten(1)
        classifier = self.classifier
        assert classifier is not None
        output: Tensor = classifier(pooled)
        return output


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _load_image(path: Path, size: int) -> Tensor:
    with Image.open(path) as img:
        array = np.asarray(img.convert("RGB").resize((size, size)))
    tensor = torch.from_numpy(array.astype(np.float32) / 255.0)
    result: Tensor = tensor.permute(2, 0, 1)
    return result


def _batched(items: list[dict[str, Any]], batch_size: int) -> list[list[dict[str, Any]]]:
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def _images_to_batch(samples: list[dict[str, Any]], root: Path, size: int) -> Tensor:
    tensors = [_load_image(root / s["path"], size) for s in samples]
    return torch.stack(tensors)


class _Trainer:
    """Shared deterministic loop with per-epoch checkpointing and early stop."""

    def __init__(
        self,
        manifest: TrainingManifest,
        dataset_root: Path,
        out_dir: Path,
        config: TrainConfig,
    ) -> None:
        self.manifest = manifest
        self.root = dataset_root
        self.out_dir = out_dir
        self.config = config
        _set_seeds(config.seed)
        self.model = PhenoCNN(manifest.task_type, n_classes=max(len(manifest.classes), 2))
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.history: list[dict[str, Any]] = []
        self.best_epoch = 0
        self.best_metric = float("-inf")

    # ------------------------------------------------------------------ #
    def _save_checkpoint(self, epoch: int, metric: float) -> Path:
        path = self.out_dir / f"checkpoint_epoch{epoch}.pt"
        torch.save(
            {
                "epoch": epoch,
                "state_dict": self.model.state_dict(),
                "metric": metric,
                "task_type": self.manifest.task_type,
                "seed": self.config.seed,
                "image_size": self.config.image_size,
            },
            path,
        )
        return path

    def export_torchscript(self, checkpoint_path: Path) -> Path:
        """Export the best checkpoint as a scripted module for inference."""
        checkpoint = torch.load(checkpoint_path, weights_only=True)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        scripted = torch.jit.script(self.model)
        export_path = self.out_dir / "model.torchscript"
        torch.jit.save(scripted, str(export_path))
        return export_path

    # ------------------------------------------------------------------ #
    def train(self) -> TrainOutput:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            warnings.simplefilter("ignore", DeprecationWarning)
            warnings.simplefilter("ignore", FutureWarning)
            return self._train_inner()

    def _train_inner(self) -> TrainOutput:
        train_items = list(self.manifest.train)
        val_items = list(self.manifest.val) or list(self.manifest.train)
        rng = random.Random(self.config.seed)
        best_checkpoint: Path | None = None
        epochs_without_improvement = 0

        for epoch in range(1, self.config.epochs + 1):
            self.model.train()
            # per-sample shuffle mixes classes within batches; batch-level
            # shuffling alone lets single-class batches cancel gradients
            shuffled = list(train_items)
            rng.shuffle(shuffled)
            batches = _batched(shuffled, self.config.batch_size)
            loss_sum, count = 0.0, 0
            for batch in batches:
                loss = self._step(batch)
                loss_sum += float(loss)
                count += 1

            val_metric = self._evaluate_metric(val_items)
            self.history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(loss_sum / max(count, 1), 6),
                    "val_metric": round(val_metric, 6),
                }
            )
            if val_metric >= self.best_metric:
                self.best_metric = val_metric
                self.best_epoch = epoch
                best_checkpoint = self._save_checkpoint(epoch, val_metric)
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                self._save_checkpoint(epoch, val_metric)

            if epochs_without_improvement >= self.config.patience:
                break  # early stopping

        assert best_checkpoint is not None, "training produced no checkpoint"
        torchscript = self.export_torchscript(best_checkpoint)
        final_metrics = self.final_metrics(best_checkpoint)
        return TrainOutput(
            metrics=final_metrics,
            checkpoint_path=str(best_checkpoint),
            torchscript_path=str(torchscript),
            history=self.history,
            best_epoch=self.best_epoch,
        )

    # task hooks implemented by subclasses
    def _step(self, batch: list[dict[str, Any]]) -> float:  # pragma: no cover
        raise NotImplementedError

    def _evaluate_metric(self, items: list[dict[str, Any]]) -> float:  # pragma: no cover
        raise NotImplementedError

    def final_metrics(self, checkpoint: Path) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError


class ClassificationTrainer(_Trainer):
    def _class_index(self, label: str) -> int:
        return self.manifest.classes.index(label)

    def _step(self, batch: list[dict[str, Any]]) -> float:
        images = _images_to_batch(batch, self.root, self.config.image_size)
        targets = torch.tensor([self._class_index(s["label"]) for s in batch], dtype=torch.long)
        self.optimizer.zero_grad()
        logits = self.model(images)
        loss = nn.functional.cross_entropy(logits, targets)
        loss.backward()  # type: ignore[no-untyped-call]
        self.optimizer.step()
        return float(loss.detach())

    def _predict_labels(self, items: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        self.model.eval()
        predictions: list[int] = []
        truths: list[int] = []
        with torch.no_grad():
            for batch in _batched(items, self.config.batch_size):
                images = _images_to_batch(batch, self.root, self.config.image_size)
                logits = self.model(images)
                predictions.extend(int(i) for i in logits.argmax(dim=1))
                truths.extend(self._class_index(s["label"]) for s in batch)
        return np.array(truths), np.array(predictions)

    def _evaluate_metric(self, items: list[dict[str, Any]]) -> float:
        truths, predictions = self._predict_labels(items)
        return float((truths == predictions).mean())

    def final_metrics(self, checkpoint: Path) -> dict[str, Any]:
        items = list(self.manifest.val) or list(self.manifest.train)
        truths, predictions = self._predict_labels(items)
        accuracy = float((truths == predictions).mean())
        confusion: dict[str, dict[str, int]] = {
            self.manifest.classes[t]: {
                self.manifest.classes[p]: int(((truths == t) & (predictions == p)).sum())
                for p in range(len(self.manifest.classes))
            }
            for t in range(len(self.manifest.classes))
        }
        per_class_f1: list[float] = []
        for c in range(len(self.manifest.classes)):
            tp = int(((truths == c) & (predictions == c)).sum())
            fp = int(((truths != c) & (predictions == c)).sum())
            fn = int(((truths == c) & (predictions != c)).sum())
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            per_class_f1.append(
                2 * precision * recall / (precision + recall) if precision + recall else 0.0
            )
        return {
            "accuracy": round(accuracy, 4),
            "macro_f1": round(float(np.mean(per_class_f1)), 4),
            "confusion_matrix": confusion,
        }


class SegmentationTrainer(_Trainer):
    def _mask_tensor(self, samples: list[dict[str, Any]]) -> Tensor:
        masks = []
        for s in samples:
            mask_path = self.root / s["mask"]
            encoded = np.asarray(
                Image.open(mask_path).convert("L").resize((self.config.image_size,) * 2)
            )
            masks.append((encoded > 127).astype(np.float32))
        return torch.from_numpy(np.stack(masks)).unsqueeze(1)  # (N,1,H,W)

    def _step(self, batch: list[dict[str, Any]]) -> float:
        images = _images_to_batch(batch, self.root, self.config.image_size)
        targets = self._mask_tensor(batch)
        self.optimizer.zero_grad()
        logits = self.model(images)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, targets)
        loss.backward()  # type: ignore[no-untyped-call]
        self.optimizer.step()
        return float(loss.detach())

    def _predict_masks(self, items: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        self.model.eval()
        predictions: list[np.ndarray] = []
        truths: list[np.ndarray] = []
        with torch.no_grad():
            for batch in _batched(items, self.config.batch_size):
                images = _images_to_batch(batch, self.root, self.config.image_size)
                logits = self.model(images)
                predictions.append((logits.sigmoid() > 0.5).numpy().astype(np.uint8))
                truths.append(self._mask_tensor(batch).numpy().astype(np.uint8))
        return np.concatenate(truths), np.concatenate(predictions)

    def _evaluate_metric(self, items: list[dict[str, Any]]) -> float:
        truths, predictions = self._predict_masks(items)
        return _dice(truths, predictions)

    def final_metrics(self, checkpoint: Path) -> dict[str, Any]:
        items = list(self.manifest.val) or list(self.manifest.train)
        truths, predictions = self._predict_masks(items)
        return {
            "iou": round(_iou(truths, predictions), 4),
            "dice": round(_dice(truths, predictions), 4),
        }


def _iou(truths: np.ndarray, predictions: np.ndarray) -> float:
    intersection = float(np.logical_and(truths, predictions).sum())
    union = float(np.logical_or(truths, predictions).sum())
    return intersection / union if union else 0.0


def _dice(truths: np.ndarray, predictions: np.ndarray) -> float:
    intersection = float(np.logical_and(truths, predictions).sum())
    total = float(truths.sum() + predictions.sum())
    return 2 * intersection / total if total else 0.0


class RegressionTrainer(_Trainer):
    def _value_tensor(self, samples: list[dict[str, Any]]) -> Tensor:
        values = torch.tensor([float(s["label"]) for s in samples], dtype=torch.float32)
        return values.unsqueeze(1)

    def _step(self, batch: list[dict[str, Any]]) -> float:
        images = _images_to_batch(batch, self.root, self.config.image_size)
        targets = self._value_tensor(batch)
        self.optimizer.zero_grad()
        outputs = self.model(images)
        loss = nn.functional.mse_loss(outputs, targets)
        loss.backward()  # type: ignore[no-untyped-call]
        self.optimizer.step()
        return float(loss.detach())

    def _predict_values(self, items: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        self.model.eval()
        predictions: list[float] = []
        truths: list[float] = []
        with torch.no_grad():
            for batch in _batched(items, self.config.batch_size):
                images = _images_to_batch(batch, self.root, self.config.image_size)
                outputs = self.model(images).reshape(-1)
                predictions.extend(float(v) for v in outputs)
                truths.extend(float(s["label"]) for s in batch)
        return np.array(truths), np.array(predictions)

    def _evaluate_metric(self, items: list[dict[str, Any]]) -> float:
        truths, predictions = self._predict_values(items)
        return -float(np.abs(truths - predictions).mean())  # maximize -MAE

    def final_metrics(self, checkpoint: Path) -> dict[str, Any]:
        items = list(self.manifest.val) or list(self.manifest.train)
        truths, predictions = self._predict_values(items)
        mae = float(np.abs(truths - predictions).mean())
        rmse = float(np.sqrt(((truths - predictions) ** 2).mean()))
        variance = float(((truths - truths.mean()) ** 2).sum())
        r2 = 1.0 - float(((truths - predictions) ** 2).sum()) / variance if variance else 0.0
        residuals = (truths - predictions).tolist()
        return {
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "r2": round(r2, 4),
            "residual_diagnostics": {
                "mean": round(float(np.mean(residuals)), 4),
                "std": round(float(np.std(residuals)), 4),
            },
        }


def build_trainer(
    manifest: TrainingManifest, dataset_root: Path, out_dir: Path, config: TrainConfig
) -> _Trainer:
    trainers = {
        "classification": ClassificationTrainer,
        "segmentation": SegmentationTrainer,
        "regression": RegressionTrainer,
    }
    trainer_cls = trainers.get(manifest.task_type)
    if trainer_cls is None:
        raise ValueError(f"unknown task type: {manifest.task_type!r}")
    return trainer_cls(manifest, dataset_root, out_dir, config)


def dump_config(config: TrainConfig) -> str:
    return json.dumps(config.__dict__, sort_keys=True)
