# SEAMS

**Harness Self-Evolution with Adaptive Modification Scope**

## Install

Use Python 3.13 and [uv](https://docs.astral.sh/uv/). Task evaluation requires a
Linux host with Docker, an [OpenSandbox](https://github.com/alibaba/OpenSandbox)
server, and a tool-calling OpenAI-compatible model endpoint.

```bash
uv sync --locked --group dev
cp .env.example .env
```

Set the following in `.env`:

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

`ACTOR_BASE_URL` must be reachable from task containers. On Linux, replace the
example hostname with your configured host gateway. Use the same served model
for task execution, evolution, and scope review. Set its sampling and reasoning
options in `configs/seams.yaml`. `SERPER_API_KEY` is optional for web search.

## Prepare Terminal-Bench 2.1

Obtain the official tasks at revision
`7131e4375048a0e408a8fb404b5f499d726b695b`. With the OpenSandbox server using the
same Docker image store, prepare a separate task copy:

```bash
docker build -f deploy/opensandbox/runtime.Dockerfile -t seams-runtime:local .
uv run --locked python scripts/prepare_tasks.py \
  --source /path/to/terminal-bench-2-1/tasks \
  --output /path/to/prepared/terminal-bench-2-1
```

Preparation adds the pinned NexAU runtime to each task image and updates only
the image reference in the copied task configuration. Instructions, tests, task
resources, and original data remain unchanged. Existing prepared images with
`/opt/nexau-venv/bin/nexau-harbor` can be reused. Multi-container task environments
require separate preparation; this backend uses single-container images.

## Run

Run these commands from the repository root:

```bash
uv run --locked python scripts/check_config.py --check-dataset
uv run --locked python evolve.py --config configs/seams.yaml
```

The default configuration uses 60 iterations, 20-task batches, 10 concurrent
rollouts, and one rollout per task. Initial probing is capped at 25 attempts;
uncovered atoms remain frozen. Full evaluation runs every 10 iterations using
checkpoint selection within the current 10-iteration block. Results are saved
under `experiments/`.

For a small model-and-tool smoke test and offline regression tests:

```bash
uv run --locked python scripts/smoke_agent.py --output outputs/smoke.json
uv run --locked pytest -q
```

Keep `.env` and generated run directories private. Dependency versions are fixed
in `uv.lock`; the bundled Harbor backend provides NexAU/OpenSandbox integration.
See `LICENSE` and `THIRD_PARTY_NOTICES.md` for retained third-party attribution.
