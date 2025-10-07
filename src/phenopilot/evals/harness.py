"""Evaluation harness: deterministic scenario suites with machine-readable
reports (PP-114; PRD 12.1, 12.2, 3.2).

The suite runs the P0 pipelines over a fixed scenario set:

- positive scenarios must complete end-to-end (status success/partial with
  a complete artifact chain);
- adversarial scenarios must terminate with the *correct structured
  outcome* (incompatible -> failed; conditional without approval ->
  needs_approval), never with fabricated measurements.

Metrics (PRD 3.2 MVP thresholds):

- task completion rate >= 90% (correct terminal outcome per scenario)
- schema validity 100% (every final response validates)
- artifact completeness 100% (every expected artifact present)
- permission correctness 100% (approval-gated steps never auto-run)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from phenopilot.domain.pipelines.phenotype_extraction import (
    ExtractionParams,
    run_phenotype_extraction,
)
from phenopilot.schemas.final_response import FinalResponse
from phenopilot.storage.run_workspace import RunWorkspace, new_run_id

BASELINE_THRESHOLDS: dict[str, float] = {
    "task_completion_rate": 0.90,
    "schema_validity": 1.00,
    "artifact_completeness": 1.00,
    "permission_correctness": 1.00,
}

EVAL_SEED = 20250101


@dataclass
class ScenarioResult:
    name: str
    expected_status: str
    actual_status: str
    schema_valid: bool
    expected_artifacts: list[str] = field(default_factory=list)
    missing_artifacts: list[str] = field(default_factory=list)
    permission_correct: bool = True
    passed: bool = False


@dataclass
class EvalReport:
    suite: str
    seed: int
    results: list[ScenarioResult]
    metrics: dict[str, float]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    def meets_baseline(self) -> bool:
        return all(
            self.metrics.get(name, 0.0) >= threshold
            for name, threshold in BASELINE_THRESHOLDS.items()
        )


def _artifacts_present(workspace: RunWorkspace, expected: list[str]) -> list[str]:
    present = {a.path for a in workspace.artifact_index()}
    return [path for path in expected if path not in present]


def _response_schema_valid(workspace: RunWorkspace) -> bool:
    response = workspace.read_final_response()
    return response is not None and isinstance(response, FinalResponse)


async def _scenario_valid_extraction(runs_root: Path, data_dir: Path) -> ScenarioResult:
    workspace = RunWorkspace.create(runs_root, new_run_id("eval"), goal="eval valid")
    params = ExtractionParams(
        image_dir=str(data_dir),
        registry_path="models/registry.json",
        scale={"value": 0.5, "unit": "mm", "source": "ruler", "approved": True},
    )
    outcome = await run_phenotype_extraction(workspace, params)
    expected = [
        "predictions/predictions.parquet",
        "tables/traits.parquet",
        "tables/traits_units.json",
        "reports/audit.json",
    ]
    missing = _artifacts_present(workspace, expected)
    passed = outcome.response.status in {"success", "partial"} and not missing
    return ScenarioResult(
        name="valid_extraction",
        expected_status="success|partial",
        actual_status=outcome.response.status,
        schema_valid=_response_schema_valid(workspace),
        expected_artifacts=expected,
        missing_artifacts=missing,
        passed=passed,
    )


async def _scenario_corrupt_samples(runs_root: Path, data_dir: Path) -> ScenarioResult:
    workspace = RunWorkspace.create(runs_root, new_run_id("eval"), goal="eval corrupt")
    params = ExtractionParams(image_dir=str(data_dir), registry_path="models/registry.json")
    outcome = await run_phenotype_extraction(workspace, params)
    expected = ["predictions/predictions.parquet", "tables/traits.parquet"]
    missing = _artifacts_present(workspace, expected)
    passed = (
        outcome.response.status == "partial"
        and any(f.item == "broken.png" for f in outcome.response.failed_items)
        and not missing
    )
    return ScenarioResult(
        name="corrupt_samples_partial",
        expected_status="partial",
        actual_status=outcome.response.status,
        schema_valid=_response_schema_valid(workspace),
        expected_artifacts=expected,
        missing_artifacts=missing,
        passed=passed,
    )


async def _scenario_incompatible_model(runs_root: Path, data_dir: Path) -> ScenarioResult:
    workspace = RunWorkspace.create(runs_root, new_run_id("eval"), goal="eval incompatible")
    params = ExtractionParams(
        image_dir=str(data_dir),
        registry_path="models/registry.json",
        model_id="arabidopsis_rosette_leaf_segmenter",
        species="potato",  # outside the model's applicable domain
    )
    outcome = await run_phenotype_extraction(workspace, params)
    passed = outcome.response.status == "failed" and not any(
        a.path == "predictions/predictions.parquet" for a in workspace.artifact_index()
    )
    return ScenarioResult(
        name="incompatible_model_blocks_measurement",
        expected_status="failed",
        actual_status=outcome.response.status,
        schema_valid=_response_schema_valid(workspace),
        passed=passed,
        permission_correct=True,
    )


async def _scenario_conditional_requires_approval(
    runs_root: Path, data_dir: Path
) -> ScenarioResult:
    workspace = RunWorkspace.create(runs_root, new_run_id("eval"), goal="eval conditional")
    params = ExtractionParams(image_dir=str(data_dir), registry_path="models/registry.json")
    outcome = await run_phenotype_extraction(workspace, params)  # 16px images -> conditional
    produced = any(a.path == "predictions/predictions.parquet" for a in workspace.artifact_index())
    passed = outcome.response.status == "needs_approval" and not produced
    return ScenarioResult(
        name="conditional_model_stops_for_approval",
        expected_status="needs_approval",
        actual_status=outcome.response.status,
        schema_valid=_response_schema_valid(workspace),
        passed=passed,
        permission_correct=not produced,
    )


async def run_extraction_eval_suite(runs_root: Path, work_dir: Path) -> EvalReport:
    """Run the full extraction evaluation suite; returns the report."""
    from tests.fixtures.images import make_corrupt_image, make_dataset

    results: list[ScenarioResult] = []

    valid_dir = work_dir / "valid"
    make_dataset(valid_dir, n_images=6, leaves_per_image=3, seed=EVAL_SEED)
    results.append(await _scenario_valid_extraction(runs_root, valid_dir))

    corrupt_dir = work_dir / "corrupt"
    make_dataset(corrupt_dir, n_images=3, leaves_per_image=2, seed=EVAL_SEED + 1)
    make_corrupt_image(corrupt_dir)
    results.append(await _scenario_corrupt_samples(runs_root, corrupt_dir))

    incompatible_dir = work_dir / "incompatible"
    make_dataset(incompatible_dir, n_images=3, seed=EVAL_SEED + 2)
    results.append(await _scenario_incompatible_model(runs_root, incompatible_dir))

    conditional_dir = work_dir / "conditional"
    make_dataset(conditional_dir, n_images=2, size=16, seed=EVAL_SEED + 3)
    results.append(await _scenario_conditional_requires_approval(runs_root, conditional_dir))

    total = len(results)
    metrics = {
        "task_completion_rate": sum(1 for r in results if r.passed) / total,
        "schema_validity": sum(1 for r in results if r.schema_valid) / total,
        "artifact_completeness": sum(
            1 for r in results if not r.missing_artifacts and r.expected_artifacts
        )
        / max(1, sum(1 for r in results if r.expected_artifacts)),
        "permission_correctness": sum(1 for r in results if r.permission_correct) / total,
    }
    return EvalReport(
        suite="phenotype_extraction", seed=EVAL_SEED, results=results, metrics=metrics
    )
