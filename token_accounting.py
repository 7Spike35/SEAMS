"""Provider-neutral, side-effect-free token accounting for AHE experiments.

The evolution algorithm never reads these files.  They are an observability
ledger derived from persisted NexAU traces, so collection is idempotent and
safe to repeat after resume.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any


TOKEN_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
    "reasoning_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "total_tokens",
)


def _as_nonnegative_int(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def usage_from_cleaned_trace(payload: dict[str, Any]) -> tuple[dict[str, int], str]:
    usage = payload.get("token_usage")
    if isinstance(usage, dict):
        normalized = {field: _as_nonnegative_int(usage.get(field)) for field in TOKEN_FIELDS}
        if not normalized["total_tokens"]:
            normalized["total_tokens"] = (
                normalized["prompt_tokens"] + normalized["completion_tokens"]
            )
        quality = "detailed" if (
            normalized["prompt_tokens"] or normalized["completion_tokens"]
        ) else "total_only"
        return normalized, quality

    total = _as_nonnegative_int(payload.get("total_tokens"))
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "total_tokens": total,
    }, "total_only" if total else "unavailable"


def _phase_for_path(relative: Path) -> tuple[str, str | None]:
    text = relative.as_posix()
    if "periodic_full_evaluation" in text or "full_evaluation" in text:
        return "full_evaluation", "full"
    if "/evolve/boundary/" in f"/{text}/":
        return "boundary_review", None
    if "/evolve/" in f"/{text}":
        return "evolve", None
    if "/analysis/" in f"/{text}":
        return "agent_debugger", None
    if "/input/benchmark/" in f"/{text}":
        return "actor", "iteration_batch"
    if "explore" in text:
        return "explore", None
    return "actor", None


def _task_name_for_path(path: Path) -> str | None:
    if path.name != "nexau_in_memory_tracer.cleaned.json":
        return None
    # .../<trial>/agent/nexau_in_memory_tracer.cleaned.json
    if path.parent.name == "agent":
        trial = path.parent.parent.name
        return trial.rsplit("__", 1)[0]
    return None


def _benchmark_name(config: dict[str, Any]) -> str:
    if config.get("path"):
        return Path(str(config["path"])).name
    if config.get("dataset"):
        return str(config["dataset"])
    evaluation = config.get("evaluation", {}) or {}
    harbor = evaluation.get("harbor", {}) or {}
    schedule = harbor.get("task_schedule", {}) or {}
    manifest = schedule.get("manifest_path")
    if manifest:
        return Path(str(manifest)).stem
    return str(config.get("benchmark") or "unknown")


def collect_iteration_token_usage(
    *,
    config: dict[str, Any],
    exp_dir: Path,
    iteration_dir: Path,
    iteration: int,
) -> dict[str, Any]:
    """Collect every persisted model trace for one iteration and rebuild summary."""
    records: list[dict[str, Any]] = []
    benchmark = _benchmark_name(config)
    configured_model = str(
        (config.get("vllm") or {}).get("model")
        or (config.get("llm") or {}).get("model")
        or "unknown"
    )
    formal_iteration = iteration
    schedule_path = exp_dir / "task_schedule.json"
    if schedule_path.exists():
        try:
            schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
            reservation = (schedule.get("reservations", {}) or {}).get(
                str(iteration), {}
            ) or {}
            if "formal_iteration" in reservation:
                formal_iteration = int(reservation["formal_iteration"])
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            formal_iteration = iteration
    boundary_state_path = exp_dir / "modification_boundary_state.json"
    if boundary_state_path.exists():
        try:
            boundary_state = json.loads(
                boundary_state_path.read_text(encoding="utf-8")
            )
            prepared = boundary_state.get("prepared_formal_iterations", {}) or {}
            if str(iteration) in prepared:
                formal_iteration = int(prepared[str(iteration)])
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            pass

    roots = [iteration_dir]
    periodic_dir = exp_dir / "periodic_full_evaluation" / f"iteration_{iteration:03d}"
    if periodic_dir.exists():
        roots.append(periodic_dir)
    trace_paths = sorted(
        {
            path
            for root in roots
            for path in root.rglob("nexau_in_memory_tracer.cleaned.json")
        }
    )
    for path in trace_paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError):
            continue
        usage, quality = usage_from_cleaned_trace(payload)
        relative = path.relative_to(exp_dir)
        phase, evaluation_role = _phase_for_path(relative)
        records.append(
            {
                "schema_version": "1.0",
                "experiment": exp_dir.name,
                "benchmark": benchmark,
                "model": str(payload.get("model") or configured_model),
                "provider": "vllm" if (config.get("vllm") or {}).get("enabled") else "api",
                "iteration": iteration,
                "formal_iteration": formal_iteration,
                "phase": phase,
                "evaluation_role": evaluation_role,
                "task_name": _task_name_for_path(path),
                "source_path": relative.as_posix(),
                "measurement_quality": quality,
                **usage,
            }
        )

    adb_usage = iteration_dir / "input" / "analysis" / "token_usage.json"
    if adb_usage.exists():
        try:
            payload = json.loads(adb_usage.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError):
            payload = {}
        for item in payload.get("records", []) if isinstance(payload, dict) else []:
            usage = {field: _as_nonnegative_int(item.get(field)) for field in TOKEN_FIELDS}
            records.append(
                {
                    "schema_version": "1.0",
                    "experiment": exp_dir.name,
                    "benchmark": benchmark,
                    "model": str(item.get("model") or configured_model),
                    "provider": "vllm" if (config.get("vllm") or {}).get("enabled") else "api",
                    "iteration": iteration,
                    "formal_iteration": formal_iteration,
                    "phase": "agent_debugger",
                    "evaluation_role": None,
                    "task_name": item.get("task_name"),
                    "source_path": str(adb_usage.relative_to(exp_dir)),
                    "measurement_quality": item.get("measurement_quality", "unavailable"),
                    **usage,
                }
            )

    token_dir = exp_dir / "token_usage"
    token_dir.mkdir(parents=True, exist_ok=True)
    iteration_path = token_dir / f"iteration_{iteration:03d}.json"
    iteration_path.write_text(
        json.dumps({"iteration": iteration, "records": records}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    return rebuild_token_usage_summary(exp_dir)


def rebuild_token_usage_summary(exp_dir: Path) -> dict[str, Any]:
    grouped: dict[tuple[Any, ...], dict[str, Any]] = {}
    record_count = 0
    for path in sorted((exp_dir / "token_usage").glob("iteration_*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError):
            continue
        for record in payload.get("records", []):
            record_count += 1
            key = (
                record.get("benchmark"), record.get("model"), record.get("iteration"),
                record.get("formal_iteration"), record.get("phase"),
                record.get("evaluation_role"),
            )
            if key not in grouped:
                grouped[key] = {
                    "benchmark": key[0], "model": key[1], "iteration": key[2],
                    "formal_iteration": key[3], "phase": key[4],
                    "evaluation_role": key[5], "records": 0,
                    **{field: 0 for field in TOKEN_FIELDS},
                }
            row = grouped[key]
            row["records"] += 1
            for field in TOKEN_FIELDS:
                row[field] += _as_nonnegative_int(record.get(field))

    groups = sorted(
        grouped.values(),
        key=lambda row: (str(row["benchmark"]), str(row["model"]), int(row["iteration"]), str(row["phase"])),
    )
    totals = {field: sum(row[field] for row in groups) for field in TOKEN_FIELDS}
    summary = {
        "schema_version": "1.0",
        "experiment": exp_dir.name,
        "record_count": record_count,
        "groups": groups,
        "totals": totals,
    }
    (exp_dir / "token_usage_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary
