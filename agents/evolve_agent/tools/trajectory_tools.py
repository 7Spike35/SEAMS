"""Read-only tools for browsing one iteration's batch trajectory environment."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any


MAX_PAGE_SIZE = 100
MAX_SEARCH_RESULTS = 200
MAX_EVENT_TEXT = 8_000
MAX_SEARCH_EXCERPT = 800
MAX_LEAF_CONTEXT_LINES = 50


def _error(message: str, error_type: str = "TRAJECTORY_ENVIRONMENT_ERROR") -> dict[str, Any]:
    return {
        "status": "error",
        "error": {"type": error_type, "message": message},
    }


def _environment_dir() -> Path:
    configured = os.environ.get("EVOLVE_BATCH_ENVIRONMENT", "").strip()
    if not configured:
        raise RuntimeError("EVOLVE_BATCH_ENVIRONMENT is not configured")
    path = Path(configured).resolve()
    if not path.is_dir():
        raise RuntimeError(f"Batch trajectory environment does not exist: {path}")
    return path


def _input_dir() -> Path:
    configured = os.environ.get("EVOLVE_ITERATION_INPUT", "").strip()
    if not configured:
        raise RuntimeError("EVOLVE_ITERATION_INPUT is not configured")
    path = Path(configured).resolve()
    if not path.is_dir():
        raise RuntimeError(f"Iteration input directory does not exist: {path}")
    return path


def _workspace_dir() -> Path:
    configured = os.environ.get("EVOLVE_WORKSPACE_DIR", "").strip()
    if not configured:
        raise RuntimeError("EVOLVE_WORKSPACE_DIR is not configured")
    path = Path(configured).resolve()
    if not path.is_dir():
        raise RuntimeError(f"Harness workspace does not exist: {path}")
    return path


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSONL at {path.name}:{line_number}: {exc}"
                ) from exc
            if isinstance(item, dict):
                records.append(item)
    return records


def _catalog_records() -> list[dict[str, Any]]:
    catalog = _read_json(_environment_dir() / "catalog.json")
    return list(catalog.get("records", []) or [])


def _views() -> list[dict[str, Any]]:
    return _read_jsonl(_environment_dir() / "views.jsonl")


def _find_view(record_id: str) -> dict[str, Any]:
    for view in _views():
        if view.get("record_id") == record_id:
            return view
    raise KeyError(record_id)


def _page(offset: int, limit: int) -> tuple[int, int]:
    start = max(0, int(offset))
    size = min(MAX_PAGE_SIZE, max(1, int(limit)))
    return start, size


def _clip(value: Any, limit: int = MAX_EVENT_TEXT) -> Any:
    if isinstance(value, str):
        if len(value) <= limit:
            return value
        return value[:limit] + f"\n...[tool output truncated by {len(value) - limit} chars]"
    if isinstance(value, list):
        return [_clip(item, limit) for item in value]
    if isinstance(value, dict):
        return {str(key): _clip(item, limit) for key, item in value.items()}
    return value


def _decode_json_text(value: Any) -> Any:
    """Decode deterministic event text when it contains a JSON value."""
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError, ValueError):
        return value


def _nested_values(value: Any, names: set[str]) -> list[Any]:
    """Collect named fields from nested tool inputs/outputs without diagnosis."""
    result: list[Any] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key) in names:
                result.append(item)
            result.extend(_nested_values(item, names))
    elif isinstance(value, list):
        for item in value:
            result.extend(_nested_values(item, names))
    return result


def _normal_tool_name(value: Any) -> str:
    name = str(value or "").strip()
    return name[5:].strip() if name.casefold().startswith("tool:") else name


def get_batch_overview(agent_state: Any = None) -> dict[str, Any]:
    """Return batch coverage and browsing metadata, without diagnosing failures."""
    try:
        environment = _environment_dir()
        manifest = _read_json(environment / "manifest.json")
        catalog = _catalog_records()
        result_counts = Counter(str(item.get("task_result", "unknown")) for item in catalog)
        rollout_result_counts = Counter(
            str(item.get("rollout_result", "unknown")) for item in catalog
        )
        tool_counts: Counter[str] = Counter()
        for item in catalog:
            tool_counts.update(str(name) for name in item.get("tool_names", []) or [])
        tasks_by_result: dict[str, list[str]] = {}
        for result in sorted(result_counts):
            tasks_by_result[result] = sorted(
                {
                    str(item.get("task_name"))
                    for item in catalog
                    if str(item.get("task_result")) == result
                }
            )
        return {
            "status": "success",
            "iteration": manifest.get("iteration"),
            "evaluation_role": manifest.get("evaluation_role"),
            "task_count": manifest.get("task_count"),
            "rollout_count": manifest.get("rollout_count"),
            "result_counts": dict(sorted(result_counts.items())),
            "rollout_result_counts": dict(sorted(rollout_result_counts.items())),
            "tasks_by_result": tasks_by_result,
            "timeout_tasks": manifest.get("timeout_tasks", []),
            "missing_trajectory_trials": manifest.get("missing_trajectory_trials", []),
            "tool_usage_counts": dict(tool_counts.most_common()),
            "records": catalog,
            "evidence_policy": (
                "This is a deterministic read-only index. No root cause or failure "
                "attribution is generated; trajectories.jsonl remains authoritative."
            ),
        }
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as exc:
        return _error(str(exc))


def list_trajectory_records(
    task_result: str | None = None,
    rollout_result: str | None = None,
    task_query: str | None = None,
    timed_out: bool | None = None,
    tool_name: str | None = None,
    offset: int = 0,
    limit: int = 20,
    agent_state: Any = None,
) -> dict[str, Any]:
    """Filter and paginate rollout summaries."""
    try:
        records = _catalog_records()
        if task_result:
            expected = task_result.casefold()
            records = [
                item for item in records
                if str(item.get("task_result", "")).casefold() == expected
            ]
        if rollout_result:
            expected_rollout = rollout_result.casefold()
            records = [
                item for item in records
                if str(item.get("rollout_result", "")).casefold() == expected_rollout
            ]
        if task_query:
            query = task_query.casefold()
            records = [
                item for item in records
                if query in str(item.get("task_name", "")).casefold()
                or query in str(item.get("trial_name", "")).casefold()
            ]
        if timed_out is not None:
            records = [item for item in records if bool(item.get("timed_out")) == timed_out]
        if tool_name:
            expected_tool = tool_name.casefold()
            records = [
                item for item in records
                if any(
                    expected_tool in str(name).casefold()
                    for name in item.get("tool_names", []) or []
                )
            ]
        start, size = _page(offset, limit)
        page = records[start : start + size]
        return {
            "status": "success",
            "total_matches": len(records),
            "offset": start,
            "limit": size,
            "next_offset": start + size if start + size < len(records) else None,
            "records": page,
        }
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as exc:
        return _error(str(exc))


def inspect_trajectory(
    record_id: str,
    event_offset: int = 0,
    event_limit: int = 20,
    agent_state: Any = None,
) -> dict[str, Any]:
    """Inspect one rollout as a paginated sequence of messages and tool events."""
    try:
        view = _find_view(record_id)
        events = list(view.get("events", []) or [])
        start, size = _page(event_offset, event_limit)
        return {
            "status": "success",
            "record": {
                key: _clip(value)
                for key, value in view.items()
                if key != "events"
            },
            "event_offset": start,
            "event_limit": size,
            "next_event_offset": start + size if start + size < len(events) else None,
            "events": _clip(events[start : start + size]),
            "raw_evidence_reference": (
                f"trajectories.jsonl record_id={record_id}"
            ),
        }
    except KeyError:
        return _error(f"Unknown trajectory record_id: {record_id}", "RECORD_NOT_FOUND")
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as exc:
        return _error(str(exc))


def search_trajectory_content(
    query: str,
    task_result: str | None = None,
    rollout_result: str | None = None,
    task_query: str | None = None,
    case_sensitive: bool = False,
    limit: int = 20,
    agent_state: Any = None,
) -> dict[str, Any]:
    """Search literal text across goals, events, verifier output, and exceptions."""
    try:
        needle = str(query)
        if not needle:
            return _error("query must not be empty", "INVALID_ARGUMENT")
        match_needle = needle if case_sensitive else needle.casefold()
        matches: list[dict[str, Any]] = []
        # Batch-wide literal searches often need to scan more than one page of
        # rollout events. Keep record/event browsing compact, but let this
        # dedicated search view return a larger bounded result set.
        max_matches = min(MAX_SEARCH_RESULTS, max(1, int(limit)))
        for view in _views():
            if task_result and str(view.get("task_result", "")).casefold() != task_result.casefold():
                continue
            if rollout_result and str(view.get("rollout_result", "")).casefold() != rollout_result.casefold():
                continue
            if task_query and task_query.casefold() not in str(view.get("task_name", "")).casefold():
                continue
            fields: list[tuple[str, str]] = [
                ("goal", str(view.get("goal") or "")),
                ("final_output", str(view.get("final_output") or "")),
                ("verifier_output", str(view.get("verifier_output") or "")),
                ("exception", str(view.get("exception") or "")),
            ]
            for event in view.get("events", []) or []:
                if not isinstance(event, dict):
                    continue
                event_index = event.get("event_index")
                for key in ("content", "reasoning_content", "input", "output", "error"):
                    if event.get(key):
                        fields.append((f"events[{event_index}].{key}", str(event[key])))
            for field, text in fields:
                haystack = text if case_sensitive else text.casefold()
                position = haystack.find(match_needle)
                if position < 0:
                    continue
                excerpt_start = max(0, position - MAX_SEARCH_EXCERPT // 2)
                excerpt_end = min(len(text), position + len(needle) + MAX_SEARCH_EXCERPT // 2)
                matches.append(
                    {
                        "record_id": view.get("record_id"),
                        "task_name": view.get("task_name"),
                        "task_result": view.get("task_result"),
                        "rollout_result": view.get("rollout_result"),
                        "field": field,
                        "excerpt": text[excerpt_start:excerpt_end],
                    }
                )
                if len(matches) >= max_matches:
                    return {
                        "status": "success",
                        "query": needle,
                        "matches": matches,
                        "truncated": True,
                    }
        return {
            "status": "success",
            "query": needle,
            "matches": matches,
            "truncated": False,
        }
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as exc:
        return _error(str(exc))


def compare_trajectory_records(
    left_record_id: str,
    right_record_id: str,
    event_limit: int = 30,
    agent_state: Any = None,
) -> dict[str, Any]:
    """Return two rollout views side-by-side without inferring why they differ."""
    try:
        left = _find_view(left_record_id)
        right = _find_view(right_record_id)
        size = min(MAX_PAGE_SIZE, max(1, int(event_limit)))

        def side(view: dict[str, Any]) -> dict[str, Any]:
            return {
                "record_id": view.get("record_id"),
                "task_name": view.get("task_name"),
                "trial_name": view.get("trial_name"),
                "task_result": view.get("task_result"),
                "rollout_result": view.get("rollout_result"),
                "timed_out": view.get("timed_out"),
                "goal": _clip(view.get("goal")),
                "reward": view.get("reward"),
                "exception": _clip(view.get("exception")),
                "verifier_output": _clip(view.get("verifier_output")),
                "tool_names": view.get("tool_names", []),
                "event_count": view.get("event_count", 0),
                "events": _clip(list(view.get("events", []) or [])[:size]),
                "events_truncated": int(view.get("event_count", 0)) > size,
            }

        return {
            "status": "success",
            "same_task": left.get("task_name") == right.get("task_name"),
            "left": side(left),
            "right": side(right),
            "interpretation_policy": (
                "This tool presents observed records only. The Evolve Agent must "
                "form and test any causal hypothesis."
            ),
        }
    except KeyError as exc:
        return _error(f"Unknown trajectory record_id: {exc.args[0]}", "RECORD_NOT_FOUND")
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as exc:
        return _error(str(exc))


def inspect_tool_usage_contract(
    tool_name: str,
    task_result: str | None = None,
    limit: int = 30,
    agent_state: Any = None,
) -> dict[str, Any]:
    """Expose exact observed tool inputs and environment-advertised actions.

    This is deliberately an evidence view, not a grammar inference engine. It
    helps the Evolve Agent avoid copying natural-language goal phrases into a
    tool description when the runtime exposes a different atomic protocol.
    """
    try:
        expected = _normal_tool_name(tool_name).casefold()
        if not expected:
            return _error("tool_name must not be empty", "INVALID_ARGUMENT")
        max_examples = min(MAX_PAGE_SIZE, max(1, int(limit)))
        calls: list[dict[str, Any]] = []
        admissible: set[str] = set()
        total_calls = 0
        for view in _views():
            if (
                task_result
                and str(view.get("task_result", "")).casefold()
                != task_result.casefold()
            ):
                continue
            for event in view.get("events", []) or []:
                if not isinstance(event, dict) or event.get("kind") != "tool":
                    continue
                if _normal_tool_name(event.get("tool_name")).casefold() != expected:
                    continue
                total_calls += 1
                decoded_input = _decode_json_text(event.get("input"))
                decoded_output = _decode_json_text(event.get("output"))
                for raw_actions in _nested_values(
                    decoded_output, {"admissible_actions", "admissible_commands"}
                ):
                    if isinstance(raw_actions, list):
                        admissible.update(
                            str(action).strip()
                            for action in raw_actions
                            if str(action).strip()
                        )
                if len(calls) < max_examples:
                    calls.append(
                        {
                            "record_id": view.get("record_id"),
                            "task_name": view.get("task_name"),
                            "task_result": view.get("task_result"),
                            "rollout_result": view.get("rollout_result"),
                            "input": _clip(decoded_input, 2_000),
                            "error": _clip(event.get("error"), 1_000),
                        }
                    )
        return {
            "status": "success",
            "tool_name": _normal_tool_name(tool_name),
            "observed_call_count": total_calls,
            "observed_calls_truncated": total_calls > len(calls),
            "observed_calls": calls,
            "returned_admissible_action_examples": sorted(admissible)[:MAX_PAGE_SIZE],
            "admissible_examples_truncated": len(admissible) > MAX_PAGE_SIZE,
            "evidence_policy": (
                "Only exact observed tool inputs and runtime-returned admissible "
                "actions are protocol evidence. A task goal is not itself a tool "
                "command. Any new command example must match evidence from this "
                "view or the underlying raw trajectory."
            ),
        }
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as exc:
        return _error(str(exc))


def inspect_atomic_leaf(
    leaf_id: str,
    context_lines: int = 2,
    agent_state: Any = None,
) -> dict[str, Any]:
    """Inspect one atomic leaf, its source body, and its current boundary status."""
    try:
        inventory = _read_json(_input_dir() / "atomic_leaves.json")
        leaf = next(
            (
                item for item in inventory.get("leaves", []) or []
                if item.get("leaf_id") == leaf_id
            ),
            None,
        )
        if leaf is None:
            return _error(f"Unknown atomic leaf_id: {leaf_id}", "LEAF_NOT_FOUND")
        boundary_path = _input_dir() / "modification_boundary.json"
        boundary = _read_json(boundary_path) if boundary_path.exists() else {}
        active = set(boundary.get("active_leaf_ids", []) or [])
        probationary = set(boundary.get("probationary_leaf_ids", []) or [])
        if leaf_id in active:
            status = "active_editable"
        elif leaf_id in probationary:
            status = "probationary_editable"
        else:
            status = "frozen"
        locator = leaf.get("locator", {}) or {}
        if locator.get("kind") == "virtual_create":
            return {
                "status": "success",
                "leaf": leaf,
                "boundary_status": status,
                "source": "",
                "displayed_line_range": None,
                "creation_scope": True,
                "usage": (
                    "When editable, this atom authorizes creating new assets in "
                    f"component {leaf.get('component')!r}; use normal file tools."
                ),
            }
        relative = Path(str(locator.get("path", "")))
        if relative.is_absolute() or ".." in relative.parts:
            return _error("Atomic leaf locator is outside the workspace", "INVALID_LOCATOR")
        source_path = (_workspace_dir() / relative).resolve()
        workspace = _workspace_dir()
        if workspace not in source_path.parents:
            return _error("Atomic leaf locator is outside the workspace", "INVALID_LOCATOR")
        lines = source_path.read_text(encoding="utf-8", errors="replace").splitlines()
        start_line = int(locator.get("start_line") or 1)
        end_line = int(locator.get("end_line") or len(lines))
        padding = min(MAX_LEAF_CONTEXT_LINES, max(0, int(context_lines)))
        display_start = max(1, start_line - padding)
        display_end = min(len(lines), end_line + padding)
        content = "\n".join(
            f"{line_number}| {lines[line_number - 1]}"
            for line_number in range(display_start, display_end + 1)
        )
        return {
            "status": "success",
            "leaf": leaf,
            "boundary_status": status,
            "source": _clip(content, 20_000),
            "displayed_line_range": [display_start, display_end],
        }
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as exc:
        return _error(str(exc))


__all__ = [
    "compare_trajectory_records",
    "get_batch_overview",
    "inspect_atomic_leaf",
    "inspect_trajectory",
    "inspect_tool_usage_contract",
    "list_trajectory_records",
    "search_trajectory_content",
]
