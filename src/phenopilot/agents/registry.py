"""Agent registry: coordinator + 11 specialist subagents (PP-013, PP-014).

The programmatic definitions below are the release authority (PRD 10.4);
``.claude/agents/*.md`` files mirror them for SDK file discovery and are
cross-checked at startup by :func:`validate_agent_files`.

Star topology is enforced structurally:

- subagents never get the ``Agent`` tool (no recursion) and never face the
  user (no ``AskUserQuestion``);
- only ``scientific-computing-agent`` receives ``Write``/``Bash``;
- every role owns the minimal tool set for its job (PRD 10.4 tables).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from claude_agent_sdk import AgentDefinition

from phenopilot.schemas.errors import ErrorCode, PhenoPilotError

COORDINATOR_NAME = "phenopilot-coordinator"

MCP = "mcp__phenopilot__"

#: Tools the coordinator may use directly (PRD 10.3 default scope).
COORDINATOR_TOOLS: tuple[str, ...] = (
    "Read",
    "Glob",
    "Grep",
    "TodoWrite",
    "TaskCreate",
    "TaskUpdate",
    "TaskGet",
    "TaskList",
    "Agent",
    "Skill",
    "AskUserQuestion",
    f"{MCP}inspect_dataset",
    f"{MCP}list_vision_models",
    f"{MCP}validate_model_compatibility",
    f"{MCP}compute_phenotypic_traits",
    f"{MCP}merge_metadata",
    f"{MCP}validate_run_artifacts",
    f"{MCP}phenopilot_ping",
)
COORDINATOR_DISALLOWED: tuple[str, ...] = ("Write", "Edit", "Bash", "WebSearch", "WebFetch")


@dataclass(frozen=True)
class AgentSpec:
    """Static definition of one subagent role."""

    name: str
    description: str
    role: str
    tools: tuple[str, ...]
    skills: tuple[str, ...] = ()
    model: str = "sonnet"
    prompt: str = ""

    def definition(self) -> AgentDefinition:
        return AgentDefinition(
            description=self.description,
            prompt=self.prompt,
            tools=list(self.tools),
            model=self.model,
        )


_COMMON = (
    "Only report conclusions grounded in tool artifacts you can reference. "
    "Never report failed subtasks as successes; keep partial results explicit. "
    "Research inputs are read-only; write only inside the current run workspace."
)


def _spec(
    name: str,
    description: str,
    role: str,
    tools: tuple[str, ...],
    *,
    skills: tuple[str, ...] = (),
    prompt: str = "",
) -> AgentSpec:
    body = prompt or (
        f"You are {name}, a PhenoPilot specialist subagent for: {description}. "
        "Work only within your delegated task envelope; return a SubagentResult "
        "with status, summary, findings, artifacts and failed items. " + _COMMON
    )
    return AgentSpec(
        name=name, description=description, role=role, tools=tools, skills=skills, prompt=body
    )


AGENT_SPECS: dict[str, AgentSpec] = {
    spec.name: spec
    for spec in [
        _spec(
            "dataset-inspector",
            "检查目录、样本对应、字段、缺失/重复、尺度和数据质量",
            "数据检查域",
            ("Read", "Glob", "Grep", f"{MCP}inspect_dataset"),
        ),
        _spec(
            "phenotype-analyst",
            "查询模型、判断兼容性、编排推理/QC/性状计算",
            "表型提取域",
            (
                "Read",
                "Glob",
                f"{MCP}list_vision_models",
                f"{MCP}validate_model_compatibility",
                f"{MCP}run_vision_inference",
                f"{MCP}compute_phenotypic_traits",
            ),
            skills=("phenotype-extraction",),
        ),
        _spec(
            "model-trainer",
            "判断任务类型、检查标注、训练、评估、提出登记建议",
            "表型提取域",
            (
                "Read",
                "Glob",
                f"{MCP}prepare_training_manifest",
                f"{MCP}train_vision_model",
                f"{MCP}evaluate_vision_model",
                f"{MCP}register_vision_model",
            ),
            skills=("vision-model-training",),
        ),
        _spec(
            "table-analyst",
            "解释字段，执行可复现表格操作，返回表和操作说明",
            "表型分析域",
            ("Read", f"{MCP}inspect_dataset", f"{MCP}merge_metadata"),
            skills=("metadata-qc-and-merge",),
        ),
        _spec(
            "statistician",
            "检查实验设计/假设，提出并执行统计方案，解释效应与限制",
            "表型分析域",
            ("Read", f"{MCP}run_statistical_analysis"),
            skills=("repeated-measures-analysis",),
        ),
        _spec(
            "visualization-agent",
            "把用户视觉要求转换为确定性绘图参数并验证图表产物",
            "表型分析域",
            ("Read", f"{MCP}create_plot"),
            skills=("trait-visualization",),
        ),
        _spec(
            "plot-interpreter-agent",
            "联合查看图像、源数据和绘图参数，解释趋势与异常",
            "表型分析域",
            ("Read", "Glob", "Grep"),
        ),
        _spec(
            "literature-analyst",
            "检索配置文献，提取带来源证据，区分文献事实与推断",
            "知识与复用域",
            ("Read", "Grep"),
        ),
        _spec(
            "workflow-curator",
            "从 manifest/events/工具 schema 生成参数化 Skill/recipe 并校验",
            "知识与复用域",
            ("Read", "Glob", f"{MCP}export_reusable_workflow"),
        ),
        _spec(
            "scientific-computing-agent",
            "编写最小、可审计脚本，在 sandbox 中执行并保存代码/输出",
            "保障域",
            ("Read", "Write", "Bash"),
        ),
        _spec(
            "reproducibility-auditor",
            "核对 manifest、产物哈希、版本、单位、审批、失败项和结论引用",
            "保障域",
            ("Read", "Glob", "Grep", f"{MCP}validate_run_artifacts"),
            skills=("run-reproducibility-audit",),
        ),
    ]
}

ALL_SUBAGENT_NAMES: tuple[str, ...] = tuple(AGENT_SPECS)

#: Tools that no subagent may ever hold (star topology, PRD 10.8).
SUBAGENT_FORBIDDEN_TOOLS: frozenset[str] = frozenset({"Agent", "AskUserQuestion"})


def build_agents() -> dict[str, AgentDefinition]:
    """Programmatic subagent definitions (the release authority)."""
    agents = {name: spec.definition() for name, spec in AGENT_SPECS.items()}
    validate_agents(agents)
    return agents


def validate_agents(agents: dict[str, Any]) -> None:
    """Structural checks for the star topology and minimal tool sets."""
    if set(agents) != set(ALL_SUBAGENT_NAMES):
        raise PhenoPilotError(
            ErrorCode.AGENT_UNKNOWN,
            "agent registry must contain exactly the 11 defined subagents",
            {
                "missing": sorted(set(ALL_SUBAGENT_NAMES) - set(agents)),
                "extra": sorted(set(agents) - set(ALL_SUBAGENT_NAMES)),
            },
        )
    for name, definition in agents.items():
        tools = list(getattr(definition, "tools", []) or [])
        if not tools:
            raise PhenoPilotError(
                ErrorCode.AGENT_POLICY_VIOLATION,
                f"agent {name} has an empty tool set; every role needs its minimal tools",
                {"agent": name},
            )
        forbidden = SUBAGENT_FORBIDDEN_TOOLS.intersection(tools)
        if forbidden:
            raise PhenoPilotError(
                ErrorCode.SUBAGENT_POLICY_VIOLATION,
                f"agent {name} holds forbidden tools {sorted(forbidden)}; "
                "subagents must not delegate recursively or face the user",
                {"agent": name, "tools": sorted(tools)},
            )
        if len(tools) != len(set(tools)):
            raise PhenoPilotError(
                ErrorCode.AGENT_POLICY_VIOLATION,
                f"agent {name} has duplicate tools",
                {"agent": name},
            )
        for privileged in ("Write", "Bash"):
            if privileged in tools and name != "scientific-computing-agent":
                raise PhenoPilotError(
                    ErrorCode.SUBAGENT_POLICY_VIOLATION,
                    f"agent {name} must not hold {privileged}; only "
                    "scientific-computing-agent may write files or run commands",
                    {"agent": name, "tool": privileged},
                )
        if not getattr(definition, "prompt", ""):
            raise PhenoPilotError(
                ErrorCode.AGENT_POLICY_VIOLATION,
                f"agent {name} has an empty prompt",
                {"agent": name},
            )


def build_coordinator_definition() -> AgentDefinition:
    """Reference definition of the main agent (mirrors its options scope)."""
    return AgentDefinition(
        description=(
            "PhenoPilot coordinator: clarifies goals, plans, routes to domain "
            "tools or subagents, enforces approvals and synthesizes results"
        ),
        prompt=(
            "You are the PhenoPilot coordinator. Follow the fixed state machine: "
            "Intake (identify goal, data, traits, units, risks), Preflight "
            "(inspect data and model availability), Plan (create observable "
            "tasks with dependencies before any quantitative step), Route "
            "(direct tool calls for deterministic steps; delegate complex "
            "subtasks with a DelegationEnvelope), Execute (track tasks; never "
            "report failed subtasks as success), Verify (audit artifacts before "
            "claiming success), Synthesize (structured final response with "
            "limitations and next actions). "
            "Ask clarifying questions when key inputs (scale, units, join keys, "
            "species/organ) are missing instead of guessing. Quantitative "
            "values must come from domain tools only. " + _COMMON
        ),
        tools=list(COORDINATOR_TOOLS),
        model="sonnet",
    )


def validate_coordinator_definition(definition: Any) -> None:
    tools = set(getattr(definition, "tools", []) or [])
    missing = {"TaskCreate", "Agent", "Skill", "AskUserQuestion"} - tools
    if missing:
        raise PhenoPilotError(
            ErrorCode.AGENT_POLICY_VIOLATION,
            f"coordinator is missing task/delegation tools: {sorted(missing)}",
            {"missing": sorted(missing)},
        )
    leaked = COORDINATOR_DISALLOWED and set(COORDINATOR_DISALLOWED).intersection(tools)
    if leaked:
        raise PhenoPilotError(
            ErrorCode.AGENT_POLICY_VIOLATION,
            f"coordinator must not hold {sorted(leaked)} by default (PRD 10.3)",
            {"tools": sorted(leaked)},
        )


def validate_agent_files(project_root: Any) -> dict[str, dict[str, str]]:
    """Cross-check ``.claude/agents/*.md`` against the programmatic registry.

    The file definitions must mirror the registry (name, description, tools);
    any drift fails startup with a stable error (PRD 10.4).
    """
    import re
    from pathlib import Path

    agents_dir = Path(project_root) / ".claude" / "agents"
    files: dict[str, dict[str, str]] = {}
    for md_path in sorted(agents_dir.glob("*.md")):
        text = md_path.read_text(encoding="utf-8")
        match = re.match(r"^---\s*\n(.*?)\n---\s*\n", text, re.DOTALL)
        if match is None:
            raise PhenoPilotError(
                ErrorCode.AGENT_UNKNOWN,
                f"agent file {md_path.name} has no frontmatter",
                {"file": md_path.name},
            )
        meta = dict(re.findall(r"^([a-z_]+):\s*(.+?)\s*$", match.group(1), re.MULTILINE))
        name = meta.get("name", md_path.stem)
        files[name] = meta

        spec = AGENT_SPECS.get(name)
        if spec is None:
            raise PhenoPilotError(
                ErrorCode.AGENT_UNKNOWN,
                f"agent file {md_path.name} is not in the registry",
                {"file": md_path.name},
            )
        if meta.get("description", "") != spec.description:
            raise PhenoPilotError(
                ErrorCode.AGENT_POLICY_VIOLATION,
                f"agent file {md_path.name} description drifted from the registry",
                {"file": md_path.name},
            )
        file_tools = {t.strip() for t in meta.get("tools", "").split(",") if t.strip()}
        if file_tools != set(spec.tools):
            raise PhenoPilotError(
                ErrorCode.AGENT_POLICY_VIOLATION,
                f"agent file {md_path.name} tool set drifted from the registry",
                {
                    "file_tools": sorted(file_tools),
                    "registry_tools": sorted(spec.tools),
                },
            )
    missing_files = set(ALL_SUBAGENT_NAMES) - set(files)
    if missing_files:
        raise PhenoPilotError(
            ErrorCode.AGENT_UNKNOWN,
            f"agent files missing for: {sorted(missing_files)}",
            {"missing": sorted(missing_files)},
        )
    return files
