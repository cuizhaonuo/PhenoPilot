"""Deterministic routing rules for the coordinator (PP-015; PRD FR-12A, 10.5).

At runtime the coordinator (an LLM) makes routing decisions; this module
encodes the *policy baseline* those decisions are evaluated against. The
golden eval set (tests/evals/test_agent_routing.py) checks the rules cover
the three PRD classes: should-route, should-not-route, and confusable
neighbors.
"""

from __future__ import annotations

from dataclasses import dataclass

MCP = "mcp__phenopilot__"


@dataclass(frozen=True)
class RouteDecision:
    """Where a task goes, and why."""

    target: str  # agent name, or "coordinator-direct" / "needs-clarification"
    rationale: str


#: (agent, keywords) pairs checked in order; first hit wins. Order matters:
#: interpretation before plotting, plotting before analysis, and guarantee-
#: domain catch-alls ("existing tools cannot do X") near the end.
_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "reproducibility-auditor",
        (
            "审计",
            "产物完整性",
            "复现审计",
            "产物验证",
            "audit",
            "artifact integrity",
            "validate the artifacts",
        ),
    ),
    (
        "workflow-curator",
        (
            "保存流程",
            "保存成",
            "可复用工作流",
            "工作流",
            "复用流程",
            "导出 workflow",
            "export workflow",
            "reusable workflow",
        ),
    ),
    ("literature-analyst", ("文献", "论文", "reference", "literature")),
    (
        "plot-interpreter-agent",
        (
            "解读",
            "这张图",
            "解释这张",
            "图表含义",
            "图表里",
            "interpret",
            "explain the figure",
            "explain the trend",
        ),
    ),
    (
        "visualization-agent",
        (
            "画图",
            "绘图",
            "绘制",
            "箱线图",
            "散点图",
            "曲线图",
            "折线图",
            "可视化",
            "plot",
            "figure",
            "chart",
        ),
    ),
    (
        "statistician",
        (
            "统计",
            "方差分析",
            "显著性",
            "p 值",
            "相关分析",
            "差异",
            "correlation",
            "anova",
            "repeated measures",
            "t-test",
        ),
    ),
    (
        "model-trainer",
        ("训练", "标注数据", "新模型", "fine-tune", "train a", "train the"),
    ),
    (
        "phenotype-analyst",
        (
            "推理",
            "分割",
            "分类预测",
            "性状计算",
            "叶面积",
            "可用模型",
            "查询",
            "兼容性",
            "inference",
            "segmentation",
            "list models",
            "model compatibility",
        ),
    ),
    (
        "table-analyst",
        ("合并", "元数据表", "join", "merge", "表格清洗"),
    ),
    (
        "dataset-inspector",
        (
            "盘点",
            "数据检查",
            "数据质量",
            "样本数",
            "缺失值",
            "重复键",
            "inspect",
            "inventory",
            "data quality",
            "sample count",
        ),
    ),
    (
        "scientific-computing-agent",
        (
            "临时脚本",
            "写脚本",
            "现有工具不支持",
            "现有工具无法",
            "custom script",
            "write a script",
            "ad-hoc calculation",
        ),
    ),
)

#: Goals that must NOT start any subagent (PRD 10.5: avoid overkill).
_DIRECT_RULES: tuple[tuple[str, ...], ...] = (
    ("读取一个字段", "一个字段值", "只读一个值", "查看单个文件", "single field", "read one field"),
)

_CLARIFICATION_RULES: tuple[str, ...] = ("分析一下",)


def route(objective: str) -> RouteDecision:
    """Rule-based routing decision for a natural-language objective."""
    lowered = objective.lower()
    for keywords in _DIRECT_RULES:
        if any(k.lower() in lowered for k in keywords):
            return RouteDecision(
                "coordinator-direct",
                "single-step deterministic action; a subagent would add cost without benefit",
            )
    if any(k in lowered for k in _CLARIFICATION_RULES) and len(objective.split()) < 5:
        return RouteDecision(
            "needs-clarification",
            "objective lacks data, trait or success criteria; ask before acting",
        )
    for agent, keywords in _RULES:
        if any(k.lower() in lowered for k in keywords):
            return RouteDecision(agent, f"objective matches {agent} routing keywords")
    return RouteDecision(
        "coordinator-direct",
        "no specialist matches; coordinator handles it with direct tool calls",
    )


def tools_for_decision(decision: RouteDecision) -> tuple[str, ...]:
    """The minimal tool set a routed-to agent holds (permission mapping)."""
    from phenopilot.agents.registry import AGENT_SPECS

    if decision.target in AGENT_SPECS:
        return AGENT_SPECS[decision.target].tools
    return ()
