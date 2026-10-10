"""Persistence helpers for controller-owned candidate manifests."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from .leaves import LeafChange


def _task_names(stats: dict[str, Any], result: str) -> list[str]:
    return sorted(
        str(task)
        for task, outcome in (stats.get("task_results", {}) or {}).items()
        if outcome == result
    )


def build_controller_manifest(
    *,
    iteration: int,
    leaf_changes: list[LeafChange],
    stats: dict[str, Any],
) -> dict[str, Any]:
    """Build the admission manifest from the observed workspace diff.

    The Evolve Agent may explain its intent in prose, but it is not trusted to
    name files or atomic leaves.  Those fields are derived from the controller's
    semantic diff so the manifest can never widen the actual candidate boundary.
    """
    leaf_ids = sorted({change.leaf_id for change in leaf_changes})
    paths = sorted({change.path for change in leaf_changes})
    return {
        "schema_version": 1,
        "iteration": iteration,
        "generated_by": "atomic-evolution-controller",
        "changes": [
            {
                "id": "controller-change-set-001",
                "type": "improvement",
                "description": "Controller-generated manifest for the observed atomic workspace diff.",
                "files": paths,
                "change_set_id": f"iteration-{iteration:03d}-atomic-candidate",
                "target_leaf_ids": leaf_ids,
                # Creation and in-place modification share the same change set
                # and boundary semantics. The mutation kind remains explicit
                # for audit instead of being encoded as a special tool type.
                "atomic_mutations": [
                    change.to_dict()
                    for change in sorted(
                        leaf_changes, key=lambda item: item.leaf_id
                    )
                ],
                # Discovery tasks and probation tasks are deliberately disjoint.
                # Keep the discovery evidence for audit, but never use those
                # task IDs as paired probation predictions.
                "evaluation_mode": "paired_candidate_baseline",
                "discovery_evidence": {
                    "failed_tasks": _task_names(stats, "fail"),
                    "passed_tasks": _task_names(stats, "pass"),
                    "exception_tasks": _task_names(stats, "exception"),
                },
            }
        ],
    }


def save_controller_manifest(
    exp_dir: Path,
    *,
    iteration: int,
    leaf_changes: list[LeafChange],
    stats: dict[str, Any],
) -> tuple[dict[str, Any], Path]:
    """Atomically persist and archive a controller-owned manifest."""
    manifest = build_controller_manifest(
        iteration=iteration,
        leaf_changes=leaf_changes,
        stats=stats,
    )
    encoded = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    root_path = exp_dir / "change_manifest.json"
    temporary = root_path.with_suffix(".json.tmp")
    temporary.write_text(encoded, encoding="utf-8")
    temporary.replace(root_path)

    evolve_dir = exp_dir / "runs" / f"iteration_{iteration:03d}" / "evolve"
    evolve_dir.mkdir(parents=True, exist_ok=True)
    archived = evolve_dir / "change_manifest.json"
    archived.write_text(encoded, encoding="utf-8")
    return manifest, archived


def load_change_manifest(exp_dir: Path, iteration: int) -> dict[str, Any] | None:
    iter_dir = exp_dir / "runs" / f"iteration_{iteration:03d}"
    for candidate in (
        exp_dir / "change_manifest.json",
        iter_dir / "evolve" / "change_manifest.json",
        iter_dir / "change_manifest.json",
    ):
        if not candidate.exists():
            continue
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if data.get("iteration") == iteration:
            return data
    return None


def archive_change_manifest(exp_dir: Path, iteration: int) -> Path | None:
    src = exp_dir / "change_manifest.json"
    if not src.exists():
        return None
    try:
        data = json.loads(src.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if data.get("iteration") != iteration:
        return None
    evolve_dir = exp_dir / "runs" / f"iteration_{iteration:03d}" / "evolve"
    evolve_dir.mkdir(parents=True, exist_ok=True)
    destination = evolve_dir / "change_manifest.json"
    shutil.copy2(src, destination)
    return destination
