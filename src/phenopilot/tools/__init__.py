"""Domain tools: in-process SDK MCP server and tool contract."""

from __future__ import annotations

from phenopilot.tools.base import (
    TOOL_SERVER_NAME,
    TOOL_SERVER_VERSION,
    DomainTool,
    ToolContext,
    ToolHandler,
    set_tool_run_context,
)
from phenopilot.tools.meta import build_ping_tool
from phenopilot.tools.server import create_phenopilot_mcp_server


def build_domain_tools() -> list[DomainTool]:
    """All implemented domain tools (full PP-101..PP-209 scope)."""
    from phenopilot.tools.audit_tools import build_validate_run_artifacts_tool
    from phenopilot.tools.create_plot import build_create_plot_tool
    from phenopilot.tools.data import build_inspect_dataset_tool, build_merge_metadata_tool
    from phenopilot.tools.literature_tools import build_search_literature_tool
    from phenopilot.tools.stats_tools import build_run_statistical_analysis_tool
    from phenopilot.tools.training_tools import (
        build_evaluate_vision_model_tool,
        build_prepare_training_manifest_tool,
        build_register_vision_model_tool,
        build_train_vision_model_tool,
    )
    from phenopilot.tools.vision_tools import (
        build_compute_phenotypic_traits_tool,
        build_list_vision_models_tool,
        build_run_vision_inference_tool,
        build_validate_model_compatibility_tool,
    )
    from phenopilot.tools.workflow_tools import build_export_reusable_workflow_tool

    return [
        build_ping_tool(),
        # data
        build_inspect_dataset_tool(),
        build_merge_metadata_tool(),
        # vision
        build_list_vision_models_tool(),
        build_validate_model_compatibility_tool(),
        build_run_vision_inference_tool(),
        build_compute_phenotypic_traits_tool(),
        # statistics / visualization
        build_run_statistical_analysis_tool(),
        build_create_plot_tool(),
        # training / registry
        build_prepare_training_manifest_tool(),
        build_train_vision_model_tool(),
        build_evaluate_vision_model_tool(),
        build_register_vision_model_tool(),
        # knowledge / reuse / audit
        build_search_literature_tool(),
        build_export_reusable_workflow_tool(),
        build_validate_run_artifacts_tool(),
    ]


__all__ = [
    "TOOL_SERVER_NAME",
    "TOOL_SERVER_VERSION",
    "DomainTool",
    "ToolContext",
    "ToolHandler",
    "build_domain_tools",
    "build_ping_tool",
    "create_phenopilot_mcp_server",
    "set_tool_run_context",
]
