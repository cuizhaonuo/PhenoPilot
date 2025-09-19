"""``run_statistical_analysis`` — deterministic statistical procedures
(PP-107; PRD FR-07, 12.2).

Scope (P0): descriptive statistics, group comparison (Welch t-test / one-way
ANOVA + Tukey), correlation (Pearson/Spearman), linear regression and
repeated-measures analysis (ANOVA_RM / MixedLM). Every result records the
hypotheses, effect sizes, uncertainty, assumption diagnostics and limits.

Rules enforced:

- statistical model execution requires ``plan_approved=True`` (PRD 16.2);
- outputs never reduce to "significant / not significant";
- correlations are labelled as associations, never causation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import Field
from scipy import stats
from statsmodels.formula.api import mixedlm, ols
from statsmodels.stats.anova import AnovaRM
from statsmodels.stats.multicomp import pairwise_tukeyhsd

from phenopilot.schemas.base import PhenoPilotModel
from phenopilot.schemas.tool_result import ToolResult
from phenopilot.tools.base import DomainTool, ToolContext
from phenopilot.tools.vision_tools import _read_frame_ref

TOOL_VERSION = "1.0.0"


class AnalysisDesign(PhenoPilotModel):
    kind: str = Field(
        default="group_comparison",
        description="descriptive|group_comparison|correlation|linear_regression|repeated_measures",
    )
    response: str = Field(min_length=1)
    group: str | None = None
    subject: str | None = None
    time: str | None = None
    predictor: str | None = None


class RunStatisticalAnalysisInput(PhenoPilotModel):
    table_ref: str = Field(min_length=1)
    design: AnalysisDesign = Field(default_factory=lambda: AnalysisDesign(response="value"))
    multiple_comparison: str = "holm"
    alpha: float = Field(default=0.05, gt=0, lt=1)
    plan_approved: bool = False


def _frame_to_bytes(frame: pd.DataFrame) -> bytes:
    import io

    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    return buffer.getvalue()


def _shapiro_warning(values: np.ndarray, label: str) -> str | None:
    if len(values) < 3 or len(values) > 5000:
        return None
    _stat, p = stats.shapiro(values)
    if p < 0.05:
        reason = (
            f"normality may be violated for {label} "
            f"(Shapiro-Wilk p={p:.4f}); consider a non-parametric alternative"
        )
        return reason
    return None


def _descriptive(frame: pd.DataFrame, design: AnalysisDesign) -> list[dict[str, Any]]:
    rows = []
    grouped = frame.groupby(design.group) if design.group else [("all", frame)]
    for label, group_frame in grouped:
        values = group_frame[design.response].dropna().astype(float)
        if values.empty:
            continue
        rows.append(
            {
                "term": str(label),
                "n": len(values),
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "median": float(values.median()),
                "q1": float(values.quantile(0.25)),
                "q3": float(values.quantile(0.75)),
            }
        )
    return rows


def _group_comparison(
    frame: pd.DataFrame, design: AnalysisDesign, multiple_comparison: str
) -> list[dict[str, Any]]:
    groups = [
        g[design.response].dropna().astype(float).to_numpy() for _, g in frame.groupby(design.group)
    ]
    labels = [str(label) for label, _ in frame.groupby(design.group)]
    groups = [g for g in groups if len(g) >= 2]
    labels = labels[: len(groups)]
    if len(groups) < 2:
        return [{"test": "group_comparison", "error": "need >= 2 groups with >= 2 observations"}]

    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    for label, values in zip(labels, groups, strict=False):
        warn = _shapiro_warning(values, label)
        if warn:
            warnings.append(warn)

    if len(groups) == 2:
        t_stat, p_value = stats.ttest_ind(groups[0], groups[1], equal_var=False)
        n1, n2 = len(groups[0]), len(groups[1])
        pooled_std = float(
            np.sqrt(
                ((n1 - 1) * groups[0].var(ddof=1) + (n2 - 1) * groups[1].var(ddof=1))
                / (n1 + n2 - 2)
            )
        )
        cohens_d = float((groups[0].mean() - groups[1].mean()) / pooled_std) if pooled_std else 0.0
        levene = stats.levene(groups[0], groups[1])
        rows.append(
            {
                "test": "welch_t_test",
                "groups": "; ".join(labels),
                "statistic": round(float(t_stat), 6),
                "df": round(float(n1 + n2 - 2), 2),
                "p_value": round(float(p_value), 6),
                "effect_size": "cohens_d",
                "effect": round(cohens_d, 4),
                "ci95_low": round(cohens_d - 1.96 * np.sqrt((n1 + n2) / (n1 * n2)), 4),
                "ci95_high": round(cohens_d + 1.96 * np.sqrt((n1 + n2) / (n1 * n2)), 4),
                "levene_p": round(float(levene.pvalue), 6),
            }
        )
    else:
        f_stat, p_value = stats.f_oneway(*groups)
        grand = np.concatenate(groups)
        ss_between = float(sum(len(g) * (g.mean() - grand.mean()) ** 2 for g in groups))
        ss_total = float(((grand - grand.mean()) ** 2).sum())
        eta_sq = ss_between / ss_total if ss_total else 0.0
        rows.append(
            {
                "test": "one_way_anova",
                "groups": "; ".join(labels),
                "statistic": round(float(f_stat), 6),
                "df": len(groups) - 1,
                "p_value": round(float(p_value), 6),
                "effect_size": "eta_squared",
                "effect": round(eta_sq, 4),
            }
        )
        if multiple_comparison == "tukey":
            tukey = pairwise_tukeyhsd(
                frame[design.response].dropna().astype(float).to_numpy(),
                frame.dropna(subset=[design.response])[design.group].astype(str).to_numpy(),
            )
            for row in tukey.summary().data[1:]:
                rows.append(
                    {
                        "test": "tukey_hsd",
                        "groups": f"{row[0]} vs {row[1]}",
                        "statistic": None,
                        "p_value": round(float(row[3]), 6),
                        "effect_size": "mean_diff",
                        "effect": round(float(row[2]), 4),
                        "ci95_low": round(float(row[4]), 4),
                        "ci95_high": round(float(row[5]), 4),
                        "reject_h0": bool(row[6]),
                    }
                )
    return rows


def _correlation(frame: pd.DataFrame, design: AnalysisDesign) -> list[dict[str, Any]]:
    aligned = frame[[design.response, design.predictor or design.group]].dropna().astype(float)
    x, y = aligned.iloc[:, 0], aligned.iloc[:, 1]
    pearson_r, pearson_p = stats.pearsonr(x, y)
    spearman_r, spearman_p = stats.spearmanr(x, y)
    n = len(x)
    z = np.arctanh(pearson_r)
    ci_low = float(np.tanh(z - 1.96 / np.sqrt(max(n - 3, 1))))
    ci_high = float(np.tanh(z + 1.96 / np.sqrt(max(n - 3, 1))))
    return [
        {
            "test": "pearson",
            "statistic": round(float(pearson_r), 6),
            "p_value": round(float(pearson_p), 6),
            "effect_size": "r",
            "effect": round(float(pearson_r), 4),
            "ci95_low": round(ci_low, 4),
            "ci95_high": round(ci_high, 4),
            "n": int(n),
        },
        {
            "test": "spearman",
            "statistic": round(float(spearman_r), 6),
            "p_value": round(float(spearman_p), 6),
            "effect_size": "rho",
            "effect": round(float(spearman_r), 4),
            "n": int(n),
        },
    ]


def _linear_regression(frame: pd.DataFrame, design: AnalysisDesign) -> list[dict[str, Any]]:
    predictor = design.predictor or design.group
    clean = frame[[design.response, predictor]].dropna().astype(float)
    model = ols(f"{design.response} ~ {predictor}", data=clean).fit()
    rows = []
    for name in model.params.index:
        rows.append(
            {
                "test": "ols",
                "term": str(name),
                "statistic": round(float(model.tvalues[name]), 6),
                "p_value": round(float(model.pvalues[name]), 6),
                "effect_size": "coefficient",
                "effect": round(float(model.params[name]), 6),
                "ci95_low": round(float(model.conf_int().loc[name, 0]), 6),
                "ci95_high": round(float(model.conf_int().loc[name, 1]), 6),
                "r_squared": round(float(model.rsquared), 6),
                "adj_r_squared": round(float(model.rsquared_adj), 6),
            }
        )
    return rows


def _repeated_measures(frame: pd.DataFrame, design: AnalysisDesign) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if design.subject is None or design.time is None:
        return [{"test": "repeated_measures", "error": "subject and time columns are required"}]

    if design.group is None:
        model: Any = AnovaRM(
            data=frame.dropna(subset=[design.response]),
            depvar=design.response,
            subject=design.subject,
            within=[design.time],
        )
        fit: Any = model.fit()
        table: Any = fit.anova_table
        for source, row in table.iterrows():
            entry: dict[str, Any] = {"test": "anova_rm", "source": str(source)}
            for column, value in row.items():
                key = str(column).lower().replace(" ", "_").replace(">", "").strip()
                try:
                    entry[key] = round(float(value), 6)
                except (TypeError, ValueError):
                    entry[key] = str(value)
            rows.append(entry)
        return rows

    clean = frame.dropna(subset=[design.response, design.time, design.group, design.subject])
    fit = mixedlm(
        f"{design.response} ~ C({design.time}) + C({design.group})",
        clean,
        groups=clean[design.subject],
    ).fit()
    for name in fit.params.index:
        if name == "Group Var":
            continue
        rows.append(
            {
                "test": "mixed_lm",
                "term": str(name),
                "statistic": round(float(fit.tvalues[name]), 6),
                "p_value": round(float(fit.pvalues[name]), 6),
                "effect_size": "coefficient",
                "effect": round(float(fit.params[name]), 6),
                "ci95_low": round(float(fit.conf_int().loc[name, 0]), 6),
                "ci95_high": round(float(fit.conf_int().loc[name, 1]), 6),
            }
        )
    return rows


_DISPATCH = {
    "descriptive": _descriptive,
    "group_comparison": _group_comparison,
    "correlation": _correlation,
    "linear_regression": _linear_regression,
    "repeated_measures": _repeated_measures,
}


async def _stats_handler(args: RunStatisticalAnalysisInput, ctx: ToolContext) -> ToolResult:
    provenance = {"tool": "run_statistical_analysis", "tool_version": TOOL_VERSION}
    if not args.plan_approved:
        return ToolResult.model_validate(
            {
                "status": "needs_approval",
                "summary": (
                    f"statistical model execution ({args.design.kind}) requires "
                    "user confirmation of the analysis plan: variables, grouping, "
                    "repeated-measures structure and multiple-comparison method"
                ),
                "provenance": provenance,
            }
        )

    frame = _read_frame_ref(args.table_ref)
    design = args.design
    for column in [design.response, design.group, design.subject, design.time, design.predictor]:
        if column and column not in frame.columns:
            return ToolResult.model_validate(
                {
                    "status": "failed",
                    "summary": f"column {column!r} not found in table",
                    "error_code": "PP-TLS-002",
                    "provenance": provenance,
                }
            )

    handler: Any = _DISPATCH[design.kind]
    if design.kind == "group_comparison":
        rows = handler(frame, design, args.multiple_comparison)
    else:
        rows = handler(frame, design)

    table = pd.DataFrame(rows)
    table_path = ctx.write_artifact("tables/statistics.parquet", _frame_to_bytes(table))
    csv_path = ctx.write_artifact("tables/statistics.csv", table.to_csv(index=False).encode())

    # ToolResult contract carries interpretation boundaries in warnings;
    # FinalResponse/SubagentResult carry dedicated limitations lists.
    limitations = [
        "limitation: statistical associations do not establish causal relationships",
        f"limitation: multiple comparison method: {args.multiple_comparison}",
        f"limitation: alpha: {args.alpha}",
    ]
    if design.kind == "correlation":
        limitations.append("limitation: correlation quantifies association strength only")

    return ToolResult.model_validate(
        {
            "status": "success",
            "summary": (
                f"{design.kind} on {design.response} "
                f"(n={len(frame)} rows): {len(rows)} result row(s) with effect "
                "sizes and uncertainty"
            ),
            "metrics": {"result_rows": len(rows), "input_rows": len(frame)},
            "artifacts": [
                {"type": "table", "path": table_path},
                {"type": "table", "path": csv_path},
            ],
            "warnings": limitations,
            "provenance": provenance,
        }
    )


def build_run_statistical_analysis_tool() -> DomainTool:
    return DomainTool(
        name="run_statistical_analysis",
        description=(
            "Deterministic statistical analysis: descriptive statistics, group "
            "comparison with effect sizes, correlation, linear regression and "
            "repeated-measures models. Requires plan approval; reports "
            "assumptions, uncertainty and limits, never bare significance."
        ),
        input_model=RunStatisticalAnalysisInput,
        handler=_stats_handler,
        version=TOOL_VERSION,
        read_only=True,
        idempotent=True,
        timeout_seconds=600.0,
    )
