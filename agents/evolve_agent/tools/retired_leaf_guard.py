"""Immediate write guard for retired free-selection Harness regions.

The guard is activated only by an isolated free-selection worker.  It snapshots
the current Harness before a mutating tool call, maps the tool's resulting diff
through the immutable H0 leaf schema, and rolls back the whole tool call when a
retired leaf was touched.  Formal evolution never sets the guard environment.
"""

from __future__ import annotations

import functools
import json
import os
import shutil
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TypeVar, cast

from evolution_strategies.leaves import (
    build_fixed_leaf_schema,
    diff_workspaces_against_schema,
)


BLOCKED_LEAVES_ENV = "EVOLVE_FREE_SELECTION_BLOCKED_LEAF_IDS"
SCHEMA_ROOT_ENV = "EVOLVE_FREE_SELECTION_SCHEMA_ROOT"
GUARD_LOG_ENV = "EVOLVE_FREE_SELECTION_GUARD_LOG"

_MUTATION_LOCK = threading.RLock()
_Result = TypeVar("_Result")


def guard_is_active() -> bool:
    """Return whether this process is handling a retired-region worker."""
    return bool(_blocked_leaf_ids())


def retired_leaf_guard_error(operation: str) -> dict[str, Any]:
    """Return a model-facing error without exposing the atomic ontology."""
    message = (
        f"{operation} was rejected because it touched a read-only Harness "
        "region retired by the selection controller. The entire tool call was "
        "rolled back; choose a different Harness component in this same update."
    )
    return {
        "content": message,
        "returnDisplay": f"Error: {message}",
        "error": {
            "message": message,
            "type": "FREE_SELECTION_RETIRED_REGION",
        },
    }


def _guard_failure_error(operation: str, error: Exception) -> dict[str, Any]:
    message = (
        f"{operation} was not applied because the free-selection write guard "
        f"could not verify the proposed change ({type(error).__name__}). The "
        "tool call was rolled back; choose another change or retry."
    )
    return {
        "content": message,
        "returnDisplay": f"Error: {message}",
        "error": {
            "message": message,
            "type": "FREE_SELECTION_GUARD_FAILURE",
        },
    }


def enforce_retired_leaf_boundary(
    function: Callable[..., _Result],
) -> Callable[..., _Result]:
    """Decorate a mutating evolve tool with free-selection rollback."""

    @functools.wraps(function)
    def wrapped(*args: Any, **kwargs: Any) -> _Result:
        blocked = _blocked_leaf_ids()
        if not blocked:
            return function(*args, **kwargs)

        with _MUTATION_LOCK:
            workspace = _required_directory("EVOLVE_WORKSPACE_DIR")
            schema_root = _required_directory(SCHEMA_ROOT_ENV)
            temporary_root = Path(
                tempfile.mkdtemp(prefix="che-retired-leaf-guard-")
            )
            before = temporary_root / "workspace"
            try:
                _copy_workspace(workspace, before)
                result = function(*args, **kwargs)
                schema = build_fixed_leaf_schema(schema_root)
                changes = diff_workspaces_against_schema(
                    before,
                    workspace,
                    schema,
                )
                violations = sorted(
                    {change.leaf_id for change in changes} & blocked
                )
                if not violations:
                    return result
                _restore_workspace(before, workspace)
                _record_rejection(function.__name__, violations)
                return cast(
                    _Result,
                    retired_leaf_guard_error(function.__name__),
                )
            except Exception as exc:
                # Guard failures are fail-closed. Preserve the exact pre-tool
                # Harness so a protection error cannot leak an illegal edit.
                if before.is_dir():
                    _restore_workspace(before, workspace)
                return cast(
                    _Result,
                    _guard_failure_error(function.__name__, exc),
                )
            finally:
                shutil.rmtree(temporary_root, ignore_errors=True)

    return wrapped


def _blocked_leaf_ids() -> set[str]:
    raw = os.environ.get(BLOCKED_LEAVES_ENV, "").strip()
    if not raw:
        return set()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Invalid {BLOCKED_LEAVES_ENV}: {exc}"
        ) from exc
    if not isinstance(payload, list):
        raise RuntimeError(f"{BLOCKED_LEAVES_ENV} must contain a JSON list")
    return {str(item) for item in payload if str(item)}


def _required_directory(variable: str) -> Path:
    raw = os.environ.get(variable, "").strip()
    if not raw:
        raise RuntimeError(f"{variable} is required by the retired-leaf guard")
    path = Path(raw).resolve()
    if not path.is_dir():
        raise RuntimeError(
            f"{variable} does not reference a directory: {path}"
        )
    return path


def _ignore_workspace_entries(
    _directory: str,
    names: list[str],
) -> set[str]:
    ignored = {"__pycache__", ".pytest_cache"}
    return ignored & set(names)


def _copy_workspace(source: Path, destination: Path) -> None:
    shutil.copytree(
        source,
        destination,
        ignore=_ignore_workspace_entries,
    )


def _restore_workspace(snapshot: Path, workspace: Path) -> None:
    for item in workspace.iterdir():
        if item.name in {"__pycache__", ".pytest_cache"}:
            continue
        if item.is_dir() and not item.is_symlink():
            shutil.rmtree(item)
        else:
            item.unlink(missing_ok=True)
    for item in snapshot.iterdir():
        destination = workspace / item.name
        if item.is_dir() and not item.is_symlink():
            shutil.copytree(item, destination)
        elif item.is_symlink():
            destination.symlink_to(os.readlink(item))
        else:
            shutil.copy2(item, destination)


def _record_rejection(operation: str, leaf_ids: list[str]) -> None:
    raw_path = os.environ.get(GUARD_LOG_ENV, "").strip()
    if not raw_path:
        return
    path = Path(raw_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "operation": operation,
        "blocked_leaf_ids": leaf_ids,
        "action": "tool_call_rolled_back",
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
