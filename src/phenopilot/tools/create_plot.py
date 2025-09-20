"""``create_plot`` — reproducible plotting (PP-108; PRD FR-07, 12.2).

Determinism rules:

- matplotlib Agg backend, fixed rcParams, no timestamps in outputs;
- every figure ships a ``plot_params.json`` recording data source hash,
  variables, units, error-bar definition, library versions and seed;
- the tool never interprets: interpretation is the plot-interpreter's job,
  based on the data and the params artifact, not on pixels.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pydantic import Field

from phenopilot.schemas.base import PhenoPilotModel
from phenopilot.schemas.tool_result import ToolResult
from phenopilot.tools.base import DomainTool, ToolContext
from phenopilot.tools.vision_tools import _read_frame_ref, _resolve_ref

TOOL_VERSION = "1.0.0"

PlotType = Literal["histogram", "box", "scatter", "regression", "time_series"]
ErrorBar = Literal["none", "sd", "se", "ci95"]


class CreatePlotInput(PhenoPilotModel):
    data_ref: str = Field(min_length=1)
    plot_type: str = "box"
    x: str | None = None
    y: str = Field(min_length=1)
    hue: str | None = None
    title: str = Field(default="", max_length=200)
    x_label: str = ""
    y_label: str = ""
    error_bar: str = "none"
    seed: int = 0
    output_name: str = Field(default="", max_length=64)
    overwrite_approved: bool = False


def _render(fig: Any, ax: Any, frame: pd.DataFrame, args: CreatePlotInput) -> None:
    """Draw the requested plot onto ``ax`` (deterministic, no interpretation)."""
    y = args.y
    if args.plot_type == "histogram":
        sns.histplot(data=frame, x=y, hue=args.hue, kde=False, ax=ax)
    elif args.plot_type == "box":
        sns.boxplot(data=frame, x=args.x, y=y, hue=args.hue, ax=ax)
    elif args.plot_type in {"scatter", "regression"}:
        if args.x is None:
            raise ValueError("scatter/regression plots require an x variable")
        sns.scatterplot(data=frame, x=args.x, y=y, hue=args.hue, ax=ax)
        if args.plot_type == "regression":
            clean = frame[[args.x, y]].dropna().astype(float)
            coefficients = np.polyfit(clean[args.x], clean[y], 1)
            xs = np.linspace(clean[args.x].min(), clean[args.x].max(), 50)
            ax.plot(xs, np.polyval(coefficients, xs), color="C3", linewidth=1.5)
    elif args.plot_type == "time_series":
        if args.x is None:
            raise ValueError("time_series plots require an x variable")
        sns.lineplot(
            data=frame,
            x=args.x,
            y=y,
            hue=args.hue,
            ax=ax,
            errorbar=("sd" if args.error_bar == "sd" else None),
        )
    else:
        raise ValueError(f"unsupported plot type: {args.plot_type!r}")

    ax.set_title(args.title or f"{y} by {args.x or 'index'}")
    ax.set_xlabel(args.x_label or args.x or "")
    ax.set_ylabel(args.y_label or y)


def _figure_bytes(frame: pd.DataFrame, args: CreatePlotInput) -> tuple[bytes, str]:
    """Render the figure; returns (png bytes, extension)."""
    import io
    import warnings

    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 120})
    np.random.seed(args.seed)

    fig, ax = plt.subplots(figsize=(6, 4))
    # third-party plotting libraries emit deprecation warnings between
    # releases; a warning must never fail a deterministic rendering
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        _render(fig, ax, frame, args)
        png = io.BytesIO()
        fig.savefig(png, format="png", metadata={"Software": "PhenoPilot"})
    plt.close(fig)
    return png.getvalue(), "png"


def _params_record(frame: pd.DataFrame, args: CreatePlotInput, data_sha256: str) -> dict[str, Any]:
    import matplotlib as mpl

    return {
        "schema_version": "1.0",
        "plot_type": args.plot_type,
        "data_source_sha256": data_sha256,
        "variables": {"x": args.x, "y": args.y, "hue": args.hue},
        "units": {"x": args.x_label, "y": args.y_label},
        "error_bar": args.error_bar,
        "seed": args.seed,
        "row_count": len(frame),
        "library_versions": {
            "matplotlib": mpl.__version__,
            "seaborn": sns.__version__,
            "pandas": pd.__version__,
        },
    }


async def _plot_handler(args: CreatePlotInput, ctx: ToolContext) -> ToolResult:
    provenance = {"tool": "create_plot", "tool_version": TOOL_VERSION}
    frame = _read_frame_ref(args.data_ref)
    if args.y not in frame.columns:
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": f"y variable {args.y!r} not found in data",
                "error_code": "PP-TLS-002",
                "provenance": provenance,
            }
        )

    raw_bytes = Path(_resolve_ref(args.data_ref)).read_bytes()
    data_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    name = args.output_name or f"{args.plot_type}_{args.y}"
    figure_path = f"figures/{name}.png"
    if (
        ctx.workspace is not None
        and (ctx.workspace.root / figure_path).exists()
        and not args.overwrite_approved
    ):
        return ToolResult.model_validate(
            {
                "status": "needs_approval",
                "summary": f"figure {figure_path} already exists; overwriting requires approval",
                "provenance": provenance,
            }
        )

    try:
        png, _ext = _figure_bytes(frame, args)
    except ValueError as exc:
        return ToolResult.model_validate(
            {
                "status": "failed",
                "summary": str(exc),
                "error_code": "PP-TLS-002",
                "provenance": provenance,
            }
        )

    figure_artifact = ctx.write_artifact(figure_path, png)
    params = _params_record(frame, args, data_sha256)
    params_artifact = ctx.write_artifact(
        f"figures/{name}.plot_params.json",
        (json.dumps(params, indent=2, sort_keys=True) + "\n").encode(),
    )
    return ToolResult.model_validate(
        {
            "status": "success",
            "summary": (
                f"{args.plot_type} plot of {args.y}"
                f"{f' by {args.x}' if args.x else ''} saved to {figure_artifact}; "
                "interpretation must be based on data and plot params, not pixels"
            ),
            "metrics": {"rows": len(frame), "data_sha256_prefix": data_sha256[:12]},
            "artifacts": [
                {"type": "figure", "path": figure_artifact},
                {"type": "report", "path": params_artifact},
            ],
            "provenance": provenance,
        }
    )


def build_create_plot_tool() -> DomainTool:
    return DomainTool(
        name="create_plot",
        description=(
            "Create reproducible distribution, group-comparison, correlation, "
            "regression or time-series figures with a full plot-parameters "
            "artifact (data hash, variables, units, error bars, versions, seed)."
        ),
        input_model=CreatePlotInput,
        handler=_plot_handler,
        version=TOOL_VERSION,
        read_only=True,
        idempotent=True,
        timeout_seconds=300.0,
    )
