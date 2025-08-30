"""Project-level agent configuration (PP-002).

PhenoPilot configuration has three controlled sources:

1. ``.claude/settings.json`` — SDK project settings (permissions, sandbox,
   env). Loaded by the SDK via ``setting_sources=["project"]``; validated here
   so that missing or illegal configuration fails with a stable error code.
2. ``CLAUDE.md`` — stable project rules (must exist; loaded by the SDK).
3. ``PHENOPILOT_*`` environment variables — runtime knobs (model, budgets,
   timeouts, roots). Secrets such as ``ANTHROPIC_API_KEY`` stay in the process
   environment and are never read into configuration or logs.

Invariants enforced here:

- ``setting_sources`` is always ``["project"]`` (PRD 7.2).
- Interactive ``permission_mode`` defaults to ``"default"``; ``bypassPermissions``
  is never configurable and only granted through an explicit opt-in pair of
  environment variables intended for isolated CI (PP-008).
- Any secret-looking value in project settings or env values raises
  ``ErrorCode.CONFIG_SECRET_DETECTED``.
- Unknown configuration fields are rejected (stable errors, no silent typos).
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from phenopilot.schemas.errors import ErrorCode, PhenoPilotError
from phenopilot.security.redaction import contains_secret

EffortLevel = Literal["low", "medium", "high", "xhigh", "max"]
InteractivePermissionMode = Literal["default", "acceptEdits", "plan", "dontAsk"]

PROJECT_SETTINGS_RELATIVE = Path(".claude/settings.json")
PROJECT_RULES_RELATIVE = Path("CLAUDE.md")
DEFAULT_RUNS_ROOT = "runs"
DEFAULT_MODELS_REGISTRY = Path("models/registry.json")

_ALLOWED_SETTINGS_TOP_LEVEL_KEYS = frozenset({"permissions", "sandbox", "env", "model"})

_ENV_SPEC: dict[str, tuple[type, str]] = {
    "PHENOPILOT_MODEL": (str, "model"),
    "PHENOPILOT_FALLBACK_MODEL": (str, "fallback_model"),
    "PHENOPILOT_EFFORT": (str, "effort"),
    "PHENOPILOT_MAX_TURNS": (int, "max_turns"),
    "PHENOPILOT_MAX_BUDGET_USD": (float, "max_budget_usd"),
    "PHENOPILOT_TIMEOUT_SECONDS": (int, "wall_clock_timeout_seconds"),
    "PHENOPILOT_PERMISSION_MODE": (str, "permission_mode"),
    "PHENOPILOT_ALLOW_BYPASS_PERMISSIONS": (bool, "_allow_bypass"),
    "PHENOPILOT_BYPASS_ISOLATED_CI": (bool, "_bypass_isolated_ci"),
    "PHENOPILOT_RUNS_ROOT": (str, "runs_root"),
    "PHENOPILOT_DATA_ROOT": (str, "data_root"),
    "PHENOPILOT_MODELS_REGISTRY": (str, "models_registry_path"),
    "PHENOPILOT_SANDBOX_ENABLED": (bool, "_sandbox_enabled"),
    "PHENOPILOT_MAX_BACKGROUND_SUBAGENTS": (int, "max_background_subagents"),
    "PHENOPILOT_MAX_SUBAGENT_DEPTH": (int, "max_subagent_depth"),
    "PHENOPILOT_FILE_CHECKPOINTING": (bool, "enable_file_checkpointing"),
}


def _config_error(
    code: ErrorCode, message: str, details: dict[str, Any] | None = None
) -> PhenoPilotError:
    return PhenoPilotError(code, message, details)


class SandboxNetworkPolicy(BaseModel):
    """Sandbox network policy; network is denied by default (PRD 16.1)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    allow: bool = False
    allowed_domains: list[str] = Field(default_factory=list)
    allow_local_binding: bool = False
    allow_unix_sockets: list[str] = Field(default_factory=list)


class SandboxPolicy(BaseModel):
    """Sandbox policy mirroring the SDK ``SandboxSettings`` subset we use.

    ``fail_closed=True`` means: if the platform cannot start the sandbox,
    high-risk tasks must be refused instead of running unsandboxed (PRD 9.1).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = True
    fail_closed: bool = True
    allow_unsandboxed_commands: bool = False
    auto_allow_bash_if_sandboxed: bool = True
    excluded_commands: list[str] = Field(default_factory=list)
    network: SandboxNetworkPolicy = Field(default_factory=SandboxNetworkPolicy)

    def to_sdk_dict(self) -> dict[str, Any]:
        """Render as the ``SandboxSettings`` dict expected by ``ClaudeAgentOptions``."""
        return {
            "enabled": self.enabled,
            "autoAllowBashIfSandboxed": self.auto_allow_bash_if_sandboxed,
            "excludedCommands": list(self.excluded_commands),
            "allowUnsandboxedCommands": self.allow_unsandboxed_commands,
            "network": {
                "allow": self.network.allow,
                "allowedDomains": list(self.network.allowed_domains),
                "allowLocalBinding": self.network.allow_local_binding,
                "allowUnixSockets": list(self.network.allow_unix_sockets),
            },
        }


class PermissionsPolicy(BaseModel):
    """Default permissions policy written to project settings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    allow: list[str] = Field(default_factory=list)
    ask: list[str] = Field(default_factory=list)
    deny: list[str] = Field(default_factory=list)


class ProjectSettings(BaseModel):
    """Validated subset of ``.claude/settings.json`` (SDK project settings).

    Unknown top-level keys are rejected so that typos fail fast instead of
    silently changing SDK behaviour.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    permissions: PermissionsPolicy = Field(default_factory=PermissionsPolicy)
    sandbox: SandboxPolicy = Field(default_factory=SandboxPolicy)
    env: dict[str, str] = Field(default_factory=dict)
    model: str | None = None


class RuntimeConfig(BaseModel):
    """Resolved PhenoPilot runtime configuration.

    ``setting_sources`` is a fixed property, not a field: callers cannot
    widen it to user/local sources (PRD 7.2).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = "1.0"

    # Model selection (PRD 7.2: configurable, never hardcoded in business code)
    model: str | None = None
    fallback_model: str | None = None
    effort: EffortLevel | None = None
    max_turns: int = Field(default=40, ge=1)
    max_budget_usd: float | None = Field(default=None, gt=0)
    wall_clock_timeout_seconds: int = Field(default=3600, ge=1)

    # Permissions: interactive default; bypass only via explicit CI opt-in
    permission_mode: InteractivePermissionMode = "default"
    allow_bypass_permissions: bool = False

    # Sandbox
    sandbox: SandboxPolicy = Field(default_factory=SandboxPolicy)

    # Paths
    project_root: Path
    runs_root: Path = Path(DEFAULT_RUNS_ROOT)
    data_root: Path | None = None
    models_registry_path: Path = DEFAULT_MODELS_REGISTRY

    # Subagent governance (PRD 18)
    max_background_subagents: int = Field(default=2, ge=0)
    max_subagent_depth: int = Field(default=1, ge=1)

    # File checkpointing for interactive sessions (PRD FR-15A, 14.1)
    enable_file_checkpointing: bool = True

    @property
    def setting_sources(self) -> list[str]:
        """Fixed to project settings only; never user or local."""
        return ["project"]

    @property
    def system_prompt_append(self) -> str:
        """PhenoPilot append block layered onto the Claude Code preset."""
        return (
            "You are PhenoPilot, a plant phenotyping research coordinator. "
            "Quantitative results must come from PhenoPilot domain tools, never "
            "from your own estimates. Follow run-workspace, approval and audit "
            "rules in CLAUDE.md."
        )


def _parse_env_value(name: str, raw_type: type, raw: str) -> Any:
    try:
        if raw_type is bool:
            lowered = raw.strip().lower()
            if lowered in {"1", "true", "yes", "on"}:
                return True
            if lowered in {"0", "false", "no", "off", ""}:
                return False
            raise ValueError(f"not a boolean: {raw!r}")
        if raw_type is int:
            return int(raw)
        if raw_type is float:
            return float(raw)
        return raw
    except ValueError as exc:
        raise _config_error(
            ErrorCode.CONFIG_INVALID_ENV,
            f"invalid value for environment variable {name}",
            {"variable": name, "reason": str(exc)},
        ) from exc


def _scan_for_secrets(values: Mapping[str, str], source: str) -> None:
    for key, value in values.items():
        if contains_secret(value):
            raise _config_error(
                ErrorCode.CONFIG_SECRET_DETECTED,
                f"secret-like value detected in {source}; secrets must stay in "
                "the process environment and never enter configuration files",
                {"key": key, "source": source},
            )


def load_project_settings(project_root: Path) -> ProjectSettings:
    """Load and validate ``.claude/settings.json``.

    Raises:
        PhenoPilotError: PP-CFG-001 missing, PP-CFG-002 invalid JSON,
            PP-CFG-003 unknown/invalid field, PP-CFG-005 secret detected.
    """
    path = project_root / PROJECT_SETTINGS_RELATIVE
    if not path.is_file():
        raise _config_error(
            ErrorCode.CONFIG_MISSING,
            f"project settings not found: {PROJECT_SETTINGS_RELATIVE}",
            {"path": str(path)},
        )
    try:
        raw: Any = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise _config_error(
            ErrorCode.CONFIG_INVALID_JSON,
            f"project settings is not valid JSON: {exc.msg} (line {exc.lineno})",
            {"path": str(path), "line": exc.lineno},
        ) from exc
    if not isinstance(raw, dict):
        raise _config_error(
            ErrorCode.CONFIG_INVALID_FIELD,
            "project settings must be a JSON object",
            {"path": str(path)},
        )
    unknown = sorted(set(raw) - _ALLOWED_SETTINGS_TOP_LEVEL_KEYS)
    if unknown:
        raise _config_error(
            ErrorCode.CONFIG_INVALID_FIELD,
            f"unknown keys in project settings: {', '.join(unknown)}",
            {"path": str(path), "unknown_keys": unknown},
        )

    all_strings: dict[str, str] = {}

    def _collect_strings(node: Any, prefix: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                _collect_strings(value, f"{prefix}.{key}" if prefix else str(key))
        elif isinstance(node, list):
            for index, value in enumerate(node):
                _collect_strings(value, f"{prefix}[{index}]")
        elif isinstance(node, str):
            all_strings[prefix] = node

    _collect_strings(raw, "")
    _scan_for_secrets(all_strings, "project settings")

    env = raw.get("env", {})
    if not isinstance(env, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in env.items()
    ):
        raise _config_error(
            ErrorCode.CONFIG_INVALID_FIELD,
            "settings.env must be a mapping of strings to strings",
            {"path": str(path)},
        )
    _scan_for_secrets(env, "settings.env")
    for key in env:
        if key.startswith("PHENOPILOT_"):
            raise _config_error(
                ErrorCode.CONFIG_INVALID_FIELD,
                "PHENOPILOT_* variables must come from the process environment, "
                "not from settings.env",
                {"key": key},
            )

    try:
        settings = ProjectSettings.model_validate(
            {
                "permissions": raw.get("permissions", {}),
                "sandbox": _camel_to_snake_sandbox(raw.get("sandbox", {})),
                "env": env,
                "model": raw.get("model"),
            }
        )
    except ValidationError as exc:
        raise _config_error(
            ErrorCode.CONFIG_INVALID_FIELD,
            "project settings failed validation",
            {"path": str(path), "errors": exc.errors(include_url=False)},
        ) from exc
    return settings


def _camel_to_snake_sandbox(raw: Any) -> dict[str, Any]:
    """Map Claude Code sandbox settings keys onto our snake_case policy."""
    if not isinstance(raw, dict):
        raise _config_error(
            ErrorCode.CONFIG_INVALID_FIELD,
            "settings.sandbox must be an object",
            {},
        )
    key_map = {
        "enabled": "enabled",
        "autoAllowBashIfSandboxed": "auto_allow_bash_if_sandboxed",
        "excludedCommands": "excluded_commands",
        "allowUnsandboxedCommands": "allow_unsandboxed_commands",
    }
    mapped: dict[str, Any] = {}
    unknown = sorted(set(raw) - set(key_map) - {"network"})
    if unknown:
        raise _config_error(
            ErrorCode.CONFIG_INVALID_FIELD,
            f"unknown keys in settings.sandbox: {', '.join(unknown)}",
            {"unknown_keys": unknown},
        )
    for src, dst in key_map.items():
        if src in raw:
            mapped[dst] = raw[src]
    network = raw.get("network", {})
    if isinstance(network, dict):
        network_map = {
            "allow": "allow",
            "allowedDomains": "allowed_domains",
            "allowLocalBinding": "allow_local_binding",
            "allowUnixSockets": "allow_unix_sockets",
        }
        net_unknown = sorted(set(network) - set(network_map))
        if net_unknown:
            raise _config_error(
                ErrorCode.CONFIG_INVALID_FIELD,
                f"unknown keys in settings.sandbox.network: {', '.join(net_unknown)}",
                {"unknown_keys": net_unknown},
            )
        mapped["network"] = {network_map[k]: v for k, v in network.items() if k in network_map}
    return mapped


def load_runtime_config(
    project_root: Path,
    env: Mapping[str, str] | None = None,
) -> RuntimeConfig:
    """Resolve runtime configuration from ``PHENOPILOT_*`` environment variables.

    Args:
        project_root: repository root containing ``.claude/`` and ``CLAUDE.md``.
        env: environment mapping; defaults to ``os.environ`` (injectable for tests).

    Raises:
        PhenoPilotError: stable ``PP-CFG-*`` codes for any invalid input.
    """
    environment = dict(os.environ if env is None else env)

    values: dict[str, Any] = {"project_root": project_root}
    for name, (raw_type, field_name) in _ENV_SPEC.items():
        if name in environment and environment[name] != "":
            values[field_name] = _parse_env_value(name, raw_type, environment[name])

    env_values = {k: v for k, v in environment.items() if isinstance(v, str)}
    _scan_for_secrets(env_values, "environment")

    allow_bypass = bool(values.pop("_allow_bypass", False))
    bypass_isolated_ci = bool(values.pop("_bypass_isolated_ci", False))
    sandbox_enabled = values.pop("_sandbox_enabled", None)
    permission_mode = values.get("permission_mode")

    if permission_mode == "bypassPermissions":
        raise _config_error(
            ErrorCode.CONFIG_UNSAFE_MODE,
            "PHENOPILOT_PERMISSION_MODE cannot be 'bypassPermissions'; bypass is "
            "granted only via the explicit CI opt-in variables",
            {"variable": "PHENOPILOT_PERMISSION_MODE"},
        )

    if sandbox_enabled is False:
        if not (allow_bypass and bypass_isolated_ci):
            raise _config_error(
                ErrorCode.CONFIG_UNSAFE_MODE,
                "disabling the sandbox requires the bypass opt-in pair "
                "(PHENOPILOT_ALLOW_BYPASS_PERMISSIONS + PHENOPILOT_BYPASS_ISOLATED_CI); "
                "high-risk tasks must fail closed (PRD 9.1)",
                {},
            )
        values["sandbox"] = SandboxPolicy(enabled=False)

    if allow_bypass:
        if not bypass_isolated_ci:
            raise _config_error(
                ErrorCode.CONFIG_UNSAFE_MODE,
                "PHENOPILOT_ALLOW_BYPASS_PERMISSIONS requires "
                "PHENOPILOT_BYPASS_ISOLATED_CI=true; bypass permissions are only "
                "valid in an isolated CI container (PRD 16.1)",
                {},
            )
        values["allow_bypass_permissions"] = True

    for path_field in ("data_root", "models_registry_path"):
        if path_field in values:
            path_value = Path(str(values[path_field]))
            if not path_value.is_absolute():
                path_value = project_root / path_value
            values[path_field] = path_value

    runs_root_value = values.get("runs_root", DEFAULT_RUNS_ROOT)
    runs_root = Path(runs_root_value)
    if not runs_root.is_absolute():
        runs_root = project_root / runs_root
    values["runs_root"] = runs_root

    # Required project files: SDK loads settings + CLAUDE.md via
    # setting_sources=["project"]; fail fast with a stable code if absent.
    if not (project_root / PROJECT_SETTINGS_RELATIVE).is_file():
        raise _config_error(
            ErrorCode.CONFIG_MISSING,
            f"project settings not found: {PROJECT_SETTINGS_RELATIVE}",
            {"path": str(project_root / PROJECT_SETTINGS_RELATIVE)},
        )
    if not (project_root / PROJECT_RULES_RELATIVE).is_file():
        raise _config_error(
            ErrorCode.CONFIG_MISSING,
            f"project rules not found: {PROJECT_RULES_RELATIVE}",
            {"path": str(project_root / PROJECT_RULES_RELATIVE)},
        )

    try:
        config = RuntimeConfig.model_validate(values)
    except ValidationError as exc:
        raise _config_error(
            ErrorCode.CONFIG_INVALID_FIELD,
            "runtime configuration failed validation",
            {"errors": exc.errors(include_url=False)},
        ) from exc

    return config
