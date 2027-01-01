<div align="center">

# SEAMS: Harness Self-Evolution with Adaptive Modification Scope

<p align="center">
  <a href="https://arxiv.org/abs/2612.44407"><img src="https://img.shields.io/badge/arXiv-2612.44407-B31B1B?style=flat-square" alt="SEAMS paper on arXiv"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.13+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.13+"></a>
  <a href="https://docs.astral.sh/uv/"><img src="https://img.shields.io/badge/uv-managed-DE5FE9?style=flat-square" alt="uv"></a>
  <a href="https://github.com/7Spike35/harbor-spike"><img src="https://img.shields.io/badge/Harbor-harbor--spike-2B6291?style=flat-square&logo=github" alt="Harbor Backend"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2A9D8F?style=flat-square" alt="License: MIT"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#key-results">Key Results</a> •
  <a href="#installation">Installation</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#repository-structure">Structure</a>
</p>

</div>

---

## Overview

An agent harness orchestrates prompts, tools, memory, and execution logic—making it a key determinant of task performance, yet notoriously difficult to optimize. Existing harness self-evolution methods operate under a **fixed, predefined modification scope**, which can either exceed the evolver's capabilities (triggering performance collapse) or prevent exploring new repair opportunities as the harness evolves.

**SEAMS** (**S**elf-**E**volution with **A**daptive **M**odification **S**cope) treats **edit permissions as a persistent, evolving state** separated from harness content retention, jointly evolving both the harness and its modification scope in three stages:

1. **Atomic Decomposition**: Decomposes prompts, tools, memory, and middleware into fine-grained, diff-verifiable *atomic components* ($\mathcal{U}$), including creation atoms for structural growth.
2. **Initial Probe**: Runs isolated probes from the seed harness $H_0$ to empirically select a model-matched initial scope $S_0$, classifying each atom as *editable*, *frozen*, or *fixed*.
3. **Scope-Adaptive Self-Evolution**: Enforces scope constraints via a `Scope Controller`, retains valid runnable edits cumulatively, contracts the scope via feedback-driven freezing upon repeated regressions, and expands it via a read-only `Scope Reviewer` when new repair needs arise.

<p align="center">
  <img src="assets/method.png" alt="Overview of SEAMS" width="100%">
</p>

---

## Key Results

### Terminal-Bench 2.1 Main Results

Across three backbone models, SEAMS improves Terminal-Bench 2.1 **Pass@1 by +3.37 to +4.49 percentage points** over the strongest evaluated baseline and outperforms human-designed harnesses (Codex CLI & OpenCode CLI) by **+5.61 to +6.74 pp**, while reducing execution tokens on Qwen3.5 and DeepSeek.

| Method | Qwen3.5-35B-A3B Pass@1 ↑ | Qwen3.5 Exe-Tok ↓ | Muse-Glimmer-30B Pass@1 ↑ | Muse Exe-Tok ↓ | DeepSeek-V4-Flash Pass@1 ↑ | DeepSeek Exe-Tok ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| OpenCode CLI | 26.97 | 3.32M | 41.57 | **1.80M** | 51.69 | 1.59M |
| Codex CLI | 22.47 | 4.54M | 40.45 | 4.75M | 62.92 | 2.08M |
| Seed Harness | 24.72 | 1.39M | 35.96 | 2.63M | 58.43 | 1.94M |
| ACE | 28.09 | 1.67M | 39.33 | 3.02M | 65.17 | 1.99M |
| AHE | 26.97 | 1.42M | 43.82 | 2.63M | 66.29 | 2.31M |
| **SEAMS (Ours)** | **32.58** | **1.28M** | **47.19** | 2.99M | **69.66** | **1.51M** |

<details>
<summary><b>Matched 1.5B-Token Optimization Budget &amp; OOD Transfer (SWE-bench Verified)</b></summary>

#### Matched 1.5B-Token Optimization Budget (Terminal-Bench 2.1 Pass@1 %, including SEAMS probing &amp; scope review)

| Method | Qwen3.5-35B-A3B | DeepSeek-V4-Flash |
| :--- | :---: | :---: |
| ACE | 24.72 | 61.80 |
| AHE | 26.97 | 62.92 |
| **SEAMS (Ours)** | **31.46** | **65.16** |

#### Out-of-Distribution Transfer to SWE-bench Verified (Resolution Rate %, without further adaptation)

| Method | Qwen3.5 | Muse | DeepSeek |
| :--- | :---: | :---: | :---: |
| Seed Harness | 59.4 | 44.6 | 88.2 |
| ACE | 51.6 | 46.2 | 79.8 |
| AHE | 57.6 | 47.2 | 80.4 |
| **SEAMS (Ours)** | **60.0** | **48.4** | **88.6** |

</details>

### Evolution Stability &amp; Generalization

Across all three backbones, SEAMS avoids the sharp mid-run performance drops seen with AHE.

<p align="center">
  <img src="assets/training_curves.png" alt="Evolution trajectories across three models" width="100%">
</p>

On **held-out Terminal-Bench tasks (59/30 split)** and with **`mini-swe-agent` as the seed harness**, SEAMS matches or exceeds AHE's Pass@1 while using fewer execution tokens on both Qwen3.5 and DeepSeek.

<p align="center">
  <a href="assets/generalization.pdf">
    <img src="assets/generalization.png" alt="Pass@1 and execution tokens on the held-out split and with the mini-swe-agent seed harness (open PDF)" width="100%">
  </a>
</p>

---

## Installation

### Prerequisites

- **Python 3.13+** and **[uv](https://docs.astral.sh/uv/)**
- Linux host with **Docker** and an **[OpenSandbox](https://github.com/alibaba/OpenSandbox)** server (for containerized task execution)
- An OpenAI-compatible tool-calling LLM endpoint (e.g., vLLM)

### Setup

Dependencies—including the Harbor backend from [`7Spike35/harbor-spike`](https://github.com/7Spike35/harbor-spike) and NexAU—are managed automatically by `uv`:

```bash
git clone https://github.com/7Spike35/SEAMS.git
cd SEAMS
uv sync --locked --group dev
cp .env.example .env
```

Configure `.env` with your model endpoint, dataset path, and OpenSandbox server:

```dotenv
LLM_MODEL=your-served-model-name
LLM_API_KEY=your-model-key
LLM_BASE_URL=http://127.0.0.1:8000/v1
ACTOR_BASE_URL=http://host.docker.internal:8000/v1
TB21_DATASET=/path/to/prepared/terminal-bench-2-1
OPENSANDBOX_DOMAIN=127.0.0.1:8080
OPENSANDBOX_PROTOCOL=http
OPENSANDBOX_API_KEY=your-sandbox-key
```

> **Note:** `ACTOR_BASE_URL` must be reachable from inside task containers (replace `host.docker.internal` with your host gateway on Linux). Sampling and reasoning parameters are configured in [`configs/seams.yaml`](configs/seams.yaml).

---

## Quick Start

### 1. Prepare Terminal-Bench 2.1

Fetch Terminal-Bench 2.1 tasks (revision `7131e4375048a0e408a8fb404b5f499d726b695b`), build the runtime layer image, and prepare single-container task images:

```bash
docker build -f deploy/opensandbox/runtime.Dockerfile -t seams-runtime:local .
uv run --locked python scripts/prepare_tasks.py \
  --source /path/to/terminal-bench-2-1/tasks \
  --output /path/to/prepared/terminal-bench-2-1
```

### 2. Validate Configuration &amp; Run SEAMS

```bash
# Validate config, atomic schema, and dataset paths (no LLM calls)
uv run --locked python scripts/check_config.py --check-dataset

# Launch SEAMS evolution (default: 60 iterations, 20-task batches, 25 max initial probes)
uv run --locked python evolve.py --config configs/seams.yaml
```

Initial probing runs up to 25 probes in waves of five isolated processes.
Each probe uses four tasks, so a wave can run up to 20 tasks at once.
Set `evolution_control.dynamic_boundary.initial_boundary.selection.parallelism`
in [`configs/seams.yaml`](configs/seams.yaml) to `1` for serial probing.
Keep the original parallelism when resuming an incomplete selection.

Workers start from the same seed harness and share the eligible components
for the wave. They receive different suggestions when possible. Before paired
evaluation, each worker reserves a visit for every component in its edit.
If any component has reached its two-visit limit, the worker skips validation
and the attempt still counts toward the probe budget. After each wave, the
controller aggregates outcomes in probe order, applies hard-error exclusions,
and stops if coverage is complete.

Evolution artifacts, trajectories, scope histories, and periodic full-benchmark checkpoints are saved under `experiments/`.

### 3. Tests &amp; Smoke Check

```bash
# Run offline unit & regression test suite
uv run --locked pytest -q

# Optional: quick end-to-end model + shell tool smoke check
uv run --locked python scripts/smoke_agent.py --output outputs/smoke.json
```

---

## Repository Structure

```text
SEAMS/
├── evolve.py                   # Main evolution orchestrator (probing, paired eval, loop)
├── evolution_strategies/       # Atomic decomposition, scope controller, stability & periodic eval
│   ├── leaves.py               # Atomic component schema & diff attribution
│   ├── free_selection.py       # Isolated initial probing & S_0 selection
│   ├── dynamic_boundary.py     # Feedback-driven freezing, cooldown & probation state machine
│   ├── stability.py            # Paired evaluation & cumulative retention policy
│   └── periodic_evaluation.py  # Block-wise checkpoint selection & full evaluation
├── agents/
│   ├── code_agent_simple/      # NexAU-based seed harness (prompts, shell tool, memory)
│   └── evolve_agent/           # Evolver & read-only Scope Reviewer agent definitions
├── benchmarks/                 # Cyclic task manifest & batch scheduler
├── configs/                    # Reference SEAMS config & Terminal-Bench 2.1 manifest
├── deploy/opensandbox/         # Dockerfiles for the pinned NexAU runtime layer
├── scripts/                    # Dataset prep, config validation, and smoke test utilities
├── tests/                      # Offline regression & unit tests
└── assets/                     # Paper figures for documentation
```

---

## Acknowledgements &amp; License

SEAMS builds upon the MIT-licensed Agentic Harness Engineering framework, [NexAU](https://github.com/nex-agi/NexAU), [OpenSandbox](https://github.com/alibaba/OpenSandbox), and our Harbor compatibility fork [`7Spike35/harbor-spike`](https://github.com/7Spike35/harbor-spike). See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for details.
