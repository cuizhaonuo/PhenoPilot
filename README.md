# PhenoPilot 🌱

> A conversational research agent for plant phenotyping, statistical analysis, and reproducible reporting.

![PhenoPilot transforms plant images, metadata, and research questions into measured traits, statistical charts, and reproducible reports](docs/assets/phenopilot-overview.png)

PhenoPilot is a local-first research agent for plant science and breeding. Researchers describe a study in natural language and provide plant images, metadata, or trait tables. PhenoPilot plans the workflow, validates the data and model, invokes deterministic scientific tools, and stores every result with its supporting evidence in an isolated run workspace.

PhenoPilot does not ask a language model to estimate scientific measurements by sight. **Claude interprets the request, plans the work, and orchestrates tools; validated vision models and scientific programs perform the measurements and calculations.**

## What PhenoPilot Does

| Capability | Description |
| --- | --- |
| Image phenotyping | Inspects image datasets, validates model applicability, runs segmentation, classification, or regression, and computes traits such as leaf count, leaf area, plant diameter, perimeter, compactness, and solidity |
| Statistics and visualization | Performs group comparisons, correlations, regressions, and repeated-measures analyses with effect sizes, confidence intervals, assumption checks, and reproducible plots |
| Model lifecycle | Maintains versioned model metadata and supports training manifests, training, evaluation, and approval-gated model registration |
| Specialist-agent collaboration | Coordinates dedicated agents for dataset inspection, phenotyping, statistics, visualization, training, and reproducibility auditing |
| Scientific traceability | Records input hashes, model versions, parameters, units, tool calls, approvals, failed samples, cost, and generated artifacts |
| Safety and recovery | Keeps research inputs read-only, isolates run outputs, disables network access by default, gates risky actions, and supports session resume and fork |

## How It Works

A typical image-phenotyping workflow follows six stages:

1. Inventory images and metadata, including missing, duplicated, or corrupted samples.
2. Select candidate models from the registry and validate their species, organ, task, and input compatibility.
3. Request human approval for conditional models, batch inference, physical scaling, or other consequential steps.
4. Run vision and trait tools to produce predictions, masks, quality-control results, and trait tables.
5. Merge experimental metadata and perform an approved statistical and visualization workflow.
6. Audit the run and report an explicit success, partial-success, or failure state with recommended next actions.

A failed sample is never presented as a complete success. Every quantitative claim must trace back to a table, prediction, statistical result, or other tool artifact.

## Quick Start

### Requirements

- Linux
- Python `>=3.11,<3.12`
- [uv](https://docs.astral.sh/uv/)
- Anthropic API credentials
- A compatible CPU/GPU environment for vision inference or model training

### Install

```bash
# Development and common CPU vision workflows
uv sync --extra vision --extra dev

# GPU environment with model-training dependencies
uv sync --extra vision --extra train --extra dev
```

Keep credentials in the process environment. Do not write them to the repository, configuration files, or logs.

```bash
export ANTHROPIC_API_KEY="your-api-key"
```

### Run

Start an interactive research session:

```bash
uv run phenopilot chat --goal "Extract Arabidopsis rosette traits and compare ecotypes"
```

Run a one-shot task. The `--interactive` flag allows the workflow to request approval when required:

```bash
uv run phenopilot run --interactive \
  "Analyze the Arabidopsis images in data/, extracting leaf count and projected leaf area at 0.5 mm/px"
```

Resume or fork a previous session:

```bash
uv run phenopilot resume <run_id>
uv run phenopilot resume <run_id> --fork
```

Inspect the available specialist agents and research workflows:

```bash
uv run phenopilot agents
uv run phenopilot skills
```

Unattended batch runs fail closed. If an action requires approval and nobody is available to grant it, the run returns `needs_approval` instead of proceeding automatically.

## Run Artifacts

Every task creates an isolated `runs/<run_id>/` directory. Session history supports conversation recovery, while `manifest.json` and tool artifacts remain the source of truth for scientific reproducibility.

```text
runs/<run_id>/
├── manifest.json          # Inputs, models, parameters, approvals, status, and artifact index
├── final_response.json    # Validated structured response
├── events.jsonl           # Redacted audit events
├── inputs/                # Input inventory and hashes
├── predictions/           # Predictions and masks
├── tables/                # Trait tables, merged data, and statistical results
├── figures/               # Plots and plotting parameters
├── models/                # Model artifacts produced by this run
├── logs/                  # Task logs
└── reports/               # Dataset inspection and reproducibility audit reports
```

## Design Principles

- **One agent runtime:** Claude Agent SDK is the only agent runtime; the project does not introduce LangChain, AutoGen, or a custom tool loop.
- **Tool outputs are evidence:** the LLM does not invent quantitative traits or infer values from chart pixels.
- **Validate before measuring:** incompatible models cannot run batch inference; conditional models require validation and approval.
- **Separate planning from execution:** complex work starts with a visible plan, and statistics, training, and external transfers have explicit approval points.
- **Least privilege:** research inputs are read-only, outputs stay within the active run workspace, and network access is disabled by default.
- **Make failure explicit:** failed items, warnings, and limitations are retained, with strict distinctions among `success`, `partial`, `failed`, and `needs_approval`.

## Project Layout

```text
src/phenopilot/       CLI, agent runtime, domain tools, schemas, security, and storage
.claude/agents/       Specialist agent definitions
.claude/skills/       Reusable scientific workflows
models/registry.json  Versioned vision-model metadata
tests/                Unit, integration, security, and evaluation tests
docs/                 Examples, operations, and release documentation
memory-bank/          Product requirements, technology choices, and engineering backlog
```

## Development and Validation

```bash
uv run pytest          # Full suite; security failures block release
uv run ruff check .    # Lint
uv run mypy src        # Strict static type checking
```

Run individual test groups:

```bash
uv run pytest tests/unit
uv run pytest tests/integration
uv run pytest tests/security
uv run pytest tests/evals
```

## Documentation

- [Product requirements](memory-bank/PRD.md)
- [Technology stack and architecture decisions](memory-bank/tech-stack.md)
- [Engineering backlog](memory-bank/issues.md)
- [Image phenotyping example](docs/cases/case1-phenotype-extraction.md)
- [Statistics and visualization example](docs/cases/case2-stats-visualization.md)
- [Operations and recovery guide](docs/operations.md)
- [Release checklist](docs/release-checklist.md)

## Project Status and Limitations

PhenoPilot `0.1.0` is a local research prototype intended for development, evaluation, and controlled experiments. The synthetic reference models in the repository registry exist for deterministic testing; they are not production models for real scientific datasets.

Before using a model with a new species, organ, imaging setup, or experimental condition, researchers must validate it independently. PhenoPilot does not replace expert review of experimental design, statistical methodology, or biological conclusions.

This project currently uses a proprietary license.
