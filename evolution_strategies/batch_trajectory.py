"""Lossless batch-level trajectory artifacts for the Evolve Agent.

The evolution loop deliberately performs no diagnosis here.  It only gathers
the raw rollout artifacts into one iteration-local environment so the Evolve
Agent can inspect the complete batch without a separate diagnostic frontend or
controller-authored root cause.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

from trace_converter import extract_trace_data_from_inmemory_dump


_TRIAL_SUFFIX_RE = re.compile(r"__r\d+$")
_VIEW_TEXT_LIMIT = 50_000


def _read_json(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None


def _read_text(path: Path) -> str | None:
    if not path.exists():
        return None
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _task_name(trial_dir: Path, task_results: Mapping[str, Any]) -> str:
    base = _TRIAL_SUFFIX_RE.sub("", trial_dir.name)
    if base in task_results:
        return base
    matches = [name for name in task_results if trial_dir.name.startswith(f"{name}__")]
    return max(matches, key=len) if matches else base


def _trial_dirs(job_dir: Path) -> list[Path]:
    trials = {
        result.parent
        for result in job_dir.rglob("result.json")
        if result.parent != job_dir
    }
    trials.update(
        agent_dir.parent
        for agent_dir in job_dir.rglob("agent")
        if agent_dir.is_dir() and agent_dir.parent != job_dir
    )
    if trials:
        return sorted(trials)
    return sorted(
        child
        for child in job_dir.iterdir()
        if child.is_dir() and (child / "agent").is_dir()
    )


def _text(value: Any, *, limit: int = _VIEW_TEXT_LIMIT) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        result = value
    else:
        try:
            result = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            result = str(value)
    if len(result) <= limit:
        return result
    return result[:limit] + f"\n...[view truncated by {len(result) - limit} chars; raw record is lossless]"


def _cleaned_trajectory(trajectory: Any) -> dict[str, Any]:
    if isinstance(trajectory, dict) and isinstance(trajectory.get("messages"), list):
        return trajectory
    try:
        cleaned = extract_trace_data_from_inmemory_dump(
            trajectory,
            include_user_message=True,
            capture_errors=True,
            jsonable_output=True,
        )
        return cleaned if isinstance(cleaned, dict) else {}
    except (TypeError, ValueError, KeyError):
        return trajectory if isinstance(trajectory, dict) else {}


def _trajectory_events(trajectory: Any) -> tuple[list[dict[str, Any]], str, str]:
    """Create a deterministic browsing view without inferring failure causes."""
    cleaned = _cleaned_trajectory(trajectory)
    messages = cleaned.get("messages", []) or []
    events: list[dict[str, Any]] = []
    goal = _text(cleaned.get("user_message") or cleaned.get("input"))
    for message in messages:
        if isinstance(message, str):
            events.append(
                {"event_index": len(events), "kind": "message", "content": _text(message)}
            )
            continue
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "message")
        content = _text(message.get("content"))
        if role == "user" and not goal:
            goal = content
        if role != "system" or content:
            events.append(
                {
                    "event_index": len(events),
                    "kind": role,
                    "content": content,
                    **(
                        {"reasoning_content": _text(message.get("reasoning_content"))}
                        if message.get("reasoning_content") is not None
                        else {}
                    ),
                }
            )
        for tool_call in message.get("tool_calls", []) or []:
            if not isinstance(tool_call, dict):
                continue
            name = str(tool_call.get("name") or "unknown_tool")
            events.append(
                {
                    "event_index": len(events),
                    "kind": "tool",
                    "tool_name": name,
                    "input": _text(tool_call.get("input")),
                    "output": _text(tool_call.get("output")),
                    "error": _text(tool_call.get("error")),
                }
            )
    final_output = _text(cleaned.get("output"))
    return events, goal, final_output


def _rollout_result(result: Any, reward: str | None, exception: str | None) -> str:
    if exception and exception.strip():
        return "exception"
    value: Any = result.get("reward") if isinstance(result, dict) else None
    if value is None and reward is not None:
        value = reward.strip()
    if isinstance(value, bool):
        return "pass" if value else "fail"
    try:
        return "pass" if float(value) > 0 else "fail"
    except (TypeError, ValueError):
        return "unknown"


def write_batch_trajectory_environment(
    *,
    iteration_dir: Path,
    job_dir: Path,
    iteration: int,
    task_results: Mapping[str, Any],
    timeout_tasks: Iterable[str] = (),
    evaluation_role: str | None = None,
) -> Path:
    """Collect every rollout into one JSONL-backed evidence environment.

    The returned directory contains ``manifest.json`` and
    ``trajectories.jsonl``.  Each JSONL record embeds the complete raw tracer
    (or cleaned tracer fallback), episode, result, verifier output, and
    exception for one rollout.  No summaries or inferred root causes are
    generated.
    """
    environment_dir = iteration_dir / "input" / "batch_trajectory"
    environment_dir.mkdir(parents=True, exist_ok=True)
    records_path = environment_dir / "trajectories.jsonl"
    views_path = environment_dir / "views.jsonl"
    timeout_set = {str(task) for task in timeout_tasks}
    records: list[dict[str, Any]] = []
    missing_trajectories: list[str] = []

    views: list[dict[str, Any]] = []
    catalog_records: list[dict[str, Any]] = []
    for record_number, trial_dir in enumerate(_trial_dirs(job_dir), start=1):
        record_id = f"rollout-{record_number:04d}"
        task_name = _task_name(trial_dir, task_results)
        cleaned_path = trial_dir / "agent" / "nexau_in_memory_tracer.cleaned.json"
        raw_path = trial_dir / "agent" / "nexau_in_memory_tracer.json"
        # Prefer the untouched tracer. The cleaned tracer is only a fallback
        # for evaluators that do not retain the raw file.
        trajectory_path = raw_path if raw_path.exists() else cleaned_path
        trajectory = _read_json(trajectory_path)
        if trajectory is None:
            missing_trajectories.append(trial_dir.name)

        episode = _read_json(trial_dir / "episode.json")
        result = _read_json(trial_dir / "result.json")
        verifier_output = _read_text(trial_dir / "verifier" / "test-stdout.txt")
        reward = _read_text(trial_dir / "verifier" / "reward.txt")
        exception = _read_text(trial_dir / "exception.txt")
        rollout_result = _rollout_result(result, reward, exception)
        record = {
            "record_id": record_id,
            "task_name": task_name,
            "trial_name": trial_dir.name,
            "task_result": str(task_results.get(task_name, "unknown")),
            "rollout_result": rollout_result,
            "timed_out": task_name in timeout_set,
            "source_trial_dir": str(trial_dir),
            "trajectory_source": str(trajectory_path) if trajectory_path.exists() else None,
            "trajectory_format": (
                "raw_in_memory_tracer"
                if trajectory_path == raw_path and raw_path.exists()
                else "cleaned_in_memory_tracer"
                if cleaned_path.exists()
                else None
            ),
            "trajectory": trajectory,
            "episode": episode,
            "result": result,
            "verifier_output": verifier_output,
            "reward": reward,
            "exception": exception,
        }
        records.append(record)

        events, goal, final_output = _trajectory_events(trajectory)
        tool_names = sorted(
            {
                str(event.get("tool_name"))
                for event in events
                if event.get("kind") == "tool" and event.get("tool_name")
            }
        )
        view = {
            "record_id": record_id,
            "task_name": task_name,
            "trial_name": trial_dir.name,
            "task_result": str(task_results.get(task_name, "unknown")),
            "rollout_result": rollout_result,
            "timed_out": task_name in timeout_set,
            "goal": goal,
            "final_output": final_output,
            "verifier_output": record["verifier_output"],
            "reward": record["reward"],
            "exception": record["exception"],
            "episode": record["episode"],
            "result": record["result"],
            "event_count": len(events),
            "tool_names": tool_names,
            "events": events,
        }
        views.append(view)
        catalog_records.append(
            {
                "record_id": record_id,
                "task_name": task_name,
                "trial_name": trial_dir.name,
                "task_result": view["task_result"],
                "rollout_result": rollout_result,
                "timed_out": view["timed_out"],
                "trajectory_format": record["trajectory_format"],
                "event_count": len(events),
                "tool_names": tool_names,
                "has_exception": bool(record["exception"]),
                "reward": _text(record["reward"], limit=500),
                "goal_preview": _text(goal, limit=500),
            }
        )

    temporary_records = records_path.with_suffix(".jsonl.tmp")
    temporary_records.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False, default=str) + "\n"
            for record in records
        ),
        encoding="utf-8",
    )
    temporary_records.replace(records_path)
    temporary_views = views_path.with_suffix(".jsonl.tmp")
    temporary_views.write_text(
        "".join(
            json.dumps(view, ensure_ascii=False, default=str) + "\n"
            for view in views
        ),
        encoding="utf-8",
    )
    temporary_views.replace(views_path)

    catalog = {
        "schema_version": 1,
        "record_count": len(catalog_records),
        "records": catalog_records,
    }
    catalog_path = environment_dir / "catalog.json"
    temporary_catalog = catalog_path.with_suffix(".json.tmp")
    temporary_catalog.write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_catalog.replace(catalog_path)

    result_counts: dict[str, int] = {}
    for result in task_results.values():
        key = str(result)
        result_counts[key] = result_counts.get(key, 0) + 1
    manifest = {
        "schema_version": 1,
        "iteration": iteration,
        "evaluation_role": evaluation_role,
        "job_dir": str(job_dir),
        "task_count": len(task_results),
        "rollout_count": len(records),
        "result_counts": result_counts,
        "timeout_tasks": sorted(timeout_set),
        "records_file": "trajectories.jsonl",
        "catalog_file": "catalog.json",
        "views_file": "views.jsonl",
        "missing_trajectory_trials": missing_trajectories,
        "method": "lossless_raw_batch_collection",
        "diagnosis": None,
    }
    manifest_path = environment_dir / "manifest.json"
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_manifest.replace(manifest_path)

    viewer = {
        "schema_version": 1,
        "environment_type": "read_only_batch_trajectory_viewer",
        "evidence_policy": (
            "catalog.json and views.jsonl are deterministic browsing indexes; "
            "trajectories.jsonl remains the lossless authoritative evidence"
        ),
        "diagnosis": None,
        "recommended_workflow": [
            "get_batch_overview",
            "list_trajectory_records",
            "inspect_trajectory or compare_trajectory_records",
            "search_trajectory_content when testing a concrete hypothesis",
            "inspect_tool_usage_contract before changing a tool contract",
            "inspect_atomic_leaf before proposing or executing a leaf change",
        ],
    }
    viewer_path = environment_dir / "viewer.json"
    temporary_viewer = viewer_path.with_suffix(".json.tmp")
    temporary_viewer.write_text(
        json.dumps(viewer, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_viewer.replace(viewer_path)
    return environment_dir


__all__ = ["write_batch_trajectory_environment"]
