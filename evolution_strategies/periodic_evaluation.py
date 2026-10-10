"""Periodic full-benchmark evaluation of retained working checkpoints.

Training batches drive evolution.  Every configured interval this module picks
the latest checkpoint or a checkpoint using repeated observations of the same
workspace fingerprint. The selected checkpoint is evaluated in an isolated
copy; the result never enters stability decisions, leaf scores, boundary
updates, modification proposals, or working-harness selection. Any recorded
best full score is a reporting statistic only.
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from benchmarks.task_manifest import TaskManifest

from .boundary import snapshot_workspace


@dataclass(frozen=True)
class PeriodicFullEvaluationPolicy:
    enabled: bool = False
    interval_iterations: int = 10
    moving_average_window: int = 3
    selection_horizon: int = 10
    manifest_partitions: tuple[str, ...] = ("stream",)
    checkpoint_selection: str = "smoothed"
    selection_scope: str = "checkpoint_horizon"

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "PeriodicFullEvaluationPolicy":
        control = config.get("evolution_control", {}) or {}
        raw = control.get("periodic_full_evaluation", {}) or {}
        selection = str(raw.get("checkpoint_selection", "smoothed"))
        if selection not in {"smoothed", "latest"}:
            raise ValueError("periodic_full_evaluation.checkpoint_selection must be smoothed or latest")
        scope = str(raw.get("selection_scope", "checkpoint_horizon"))
        if scope not in {"checkpoint_horizon", "iteration_block"}:
            raise ValueError("Invalid periodic_full_evaluation.selection_scope")
        interval = max(1, int(raw.get("interval_iterations", 10)))
        horizon = max(1, int(raw.get("selection_horizon", interval)))
        window = min(
            horizon,
            max(1, int(raw.get("moving_average_window", 3))),
        )
        partitions = tuple(
            dict.fromkeys(
                str(item).strip()
                for item in raw.get("manifest_partitions", ["stream"]) or []
                if str(item).strip()
            )
        )
        return cls(
            enabled=bool(control.get("enabled", False) and raw.get("enabled", True)),
            interval_iterations=interval,
            moving_average_window=window,
            selection_horizon=horizon,
            manifest_partitions=partitions or ("stream",),
            checkpoint_selection=selection,
            selection_scope=scope,
        )

    def due(self, iteration: int) -> bool:
        return self.enabled and iteration > 0 and iteration % self.interval_iterations == 0


def _default_state(policy: PeriodicFullEvaluationPolicy) -> dict[str, Any]:
    return {
        "schema_version": "0.1",
        "policy": asdict(policy),
        "checkpoints": [],
        "evaluations": [],
        "best_full_evaluation": None,
    }


def load_periodic_evaluation_state(
    exp_dir: Path, policy: PeriodicFullEvaluationPolicy
) -> dict[str, Any]:
    path = exp_dir / "periodic_full_evaluation.json"
    if not path.exists():
        return _default_state(policy)
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"Periodic full-evaluation state is unreadable: {path}: {exc}"
        ) from exc
    if not isinstance(state, dict):
        raise RuntimeError(f"Periodic full-evaluation state must be an object: {path}")
    state.setdefault("checkpoints", [])
    state.setdefault("evaluations", [])
    state.setdefault("best_full_evaluation", None)
    state["policy"] = asdict(policy)
    return state


def save_periodic_evaluation_state(exp_dir: Path, state: dict[str, Any]) -> None:
    path = exp_dir / "periodic_full_evaluation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def workspace_fingerprint(workspace_dir: Path) -> str:
    snapshot = snapshot_workspace(workspace_dir)
    payload = json.dumps(snapshot, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def record_champion_checkpoint(
    *,
    exp_dir: Path,
    workspace_dir: Path,
    iteration: int,
    formal_iteration: int | None = None,
    pass_rate: float,
    evaluation_role: str | None,
    champion_iteration: int | None,
    policy: PeriodicFullEvaluationPolicy,
) -> dict[str, Any]:
    """Persist the confirmed workspace and its representative iteration score."""
    state = load_periodic_evaluation_state(exp_dir, policy)
    fingerprint = workspace_fingerprint(workspace_dir)
    checkpoint_dir = exp_dir / "champion_checkpoints" / f"iteration_{iteration:03d}"
    if checkpoint_dir.exists():
        existing = workspace_fingerprint(checkpoint_dir)
        if existing != fingerprint:
            raise RuntimeError(
                "Champion checkpoint conflicts with the current resume lineage: "
                f"iteration {iteration}, {existing[:12]} != {fingerprint[:12]}"
            )
    else:
        checkpoint_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            workspace_dir,
            checkpoint_dir,
            ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache"),
        )

    entry = {
        "iteration": iteration,
        "formal_iteration": formal_iteration or iteration,
        "checkpoint_path": str(checkpoint_dir.relative_to(exp_dir)),
        "fingerprint": fingerprint,
        "pass_rate": round(float(pass_rate), 8),
        "evaluation_role": evaluation_role,
        "controller_champion_iteration": champion_iteration,
    }
    checkpoints = [
        item
        for item in state.get("checkpoints", [])
        if int(item.get("iteration", 0)) != iteration
    ]
    checkpoints.append(entry)
    state["checkpoints"] = sorted(
        checkpoints, key=lambda item: int(item["iteration"])
    )
    save_periodic_evaluation_state(exp_dir, state)
    return entry


def select_smoothed_checkpoint(
    *,
    state: dict[str, Any],
    trigger_iteration: int,
    policy: PeriodicFullEvaluationPolicy,
    trigger_formal_iteration: int | None = None,
) -> dict[str, Any] | None:
    """Select the best repeatedly observed Champion fingerprint.

    A score belongs to the exact harness fingerprint that produced it.  Mixing
    consecutive scores across fingerprint changes creates a moving average for
    a harness that never existed, so each fingerprint is smoothed independently.
    Full configured windows are preferred.  When no fingerprint has a full
    window yet, only fingerprints with the greatest available observation count
    compete; this keeps a one-off noisy score from displacing repeated evidence.
    """
    checkpoints = sorted(
        (
            item
            for item in state.get("checkpoints", [])
            if int(item.get("iteration", 0)) <= trigger_iteration
        ),
        key=lambda item: int(item["iteration"]),
    )
    if policy.selection_scope == "iteration_block":
        formal_trigger = trigger_formal_iteration if trigger_formal_iteration is not None else trigger_iteration
        block_start = ((formal_trigger - 1) // policy.interval_iterations) * policy.interval_iterations + 1
        checkpoints = [item for item in checkpoints
                       if block_start <= int(item.get("formal_iteration", item["iteration"])) <= formal_trigger]
    else:
        checkpoints = checkpoints[-policy.selection_horizon :]
    if not checkpoints:
        return None
    # Cumulative runs report the actual current harness at Full@N. Otherwise
    # a repeatedly observed older checkpoint can hide several recent updates.
    if policy.checkpoint_selection == "latest":
        checkpoints = checkpoints[-1:]
    by_fingerprint: dict[str, list[dict[str, Any]]] = {}
    for checkpoint in checkpoints:
        iteration = int(checkpoint["iteration"])
        fingerprint = str(
            checkpoint.get("fingerprint") or f"missing-fingerprint:{iteration}"
        )
        by_fingerprint.setdefault(fingerprint, []).append(checkpoint)

    candidates: list[dict[str, Any]] = []
    for fingerprint, lineage in by_fingerprint.items():
        window = lineage[-policy.moving_average_window :]
        checkpoint = window[-1]
        scores = [float(item["pass_rate"]) for item in window]
        candidates.append(
            {
                "checkpoint": checkpoint,
                "fingerprint": fingerprint,
                "moving_average": sum(scores) / len(scores),
                "window_iterations": [int(item["iteration"]) for item in window],
                "window_scores": scores,
                "observation_count": len(window),
            }
        )
    if not candidates:
        return None

    best_observation_count = max(
        int(item["observation_count"]) for item in candidates
    )
    candidates = [
        item
        for item in candidates
        if int(item["observation_count"]) == best_observation_count
    ]
    winner = max(
        candidates,
        key=lambda item: (
            float(item["moving_average"]),
            int(item["checkpoint"]["iteration"]),
        ),
    )
    return {
        "trigger_iteration": trigger_iteration,
        "selected_iteration": int(winner["checkpoint"]["iteration"]),
        "checkpoint_path": winner["checkpoint"]["checkpoint_path"],
        "fingerprint": winner["checkpoint"]["fingerprint"],
        "moving_average": round(float(winner["moving_average"]), 8),
        "window_iterations": winner["window_iterations"],
        "window_scores": winner["window_scores"],
        "observation_count": winner["observation_count"],
        "configured_window": policy.moving_average_window,
        "selection_horizon": policy.selection_horizon,
        "checkpoint_selection": policy.checkpoint_selection,
        "selection_scope": policy.selection_scope,
    }


def selected_manifest_tasks(
    manifest: TaskManifest, partitions: Iterable[str]
) -> list[Any]:
    tasks: list[Any] = []
    for partition in partitions:
        if partition not in manifest.partitions:
            raise ValueError(f"Unknown full-evaluation manifest partition: {partition}")
        tasks.extend(manifest.partitions[partition])
    if not tasks:
        raise ValueError("Periodic full evaluation selected zero manifest tasks")
    return tasks


def build_full_evaluation_config(
    config: dict[str, Any],
    *,
    manifest: TaskManifest | None,
    policy: PeriodicFullEvaluationPolicy,
) -> tuple[dict[str, Any], list[str] | None]:
    """Return an isolated config covering the full selectable task pool."""
    full_config = copy.deepcopy(config)
    backend = str(
        full_config.get("evaluation", {}).get("backend", "harbor")
    ).strip().lower()
    task_ids: list[str] | None = None
    if manifest is not None:
        tasks = selected_manifest_tasks(manifest, policy.manifest_partitions)
        task_ids = [task.id for task in tasks]
        if backend == "harbor":
            full_config.setdefault("evaluation", {}).setdefault("harbor", {}).pop(
                "task_schedule", None
            )
            full_config["task_names"] = task_ids
            full_config["exclude_task_names"] = []
        elif backend == "alfworld":
            alfworld = full_config.setdefault("evaluation", {}).setdefault(
                "alfworld", {}
            )
            alfworld.pop("task_schedule", None)
            alfworld["_resolved_task_batch"] = {
                "role": "periodic_full_evaluation",
                "partition": "+".join(policy.manifest_partitions),
                "task_ids": task_ids,
                "games": [
                    {"split": task.split, "game_file": task.game_file}
                    for task in tasks
                ],
            }
    elif backend == "harbor":
        # An explicit task_names list usually describes the ordinary search
        # batch. With no pinned manifest, omitting -t is Harbor's full-pool
        # operation; retain explicit excludes as the selectable-pool contract.
        full_config["task_names"] = []
    elif backend == "alfworld":
        full_config.setdefault("evaluation", {}).setdefault("alfworld", {}).pop(
            "_resolved_task_batch", None
        )
    return full_config, task_ids


def evaluation_for_trigger(
    state: dict[str, Any], trigger_iteration: int
) -> dict[str, Any] | None:
    return next(
        (
            item
            for item in state.get("evaluations", [])
            if int(item.get("trigger_iteration", 0)) == trigger_iteration
            and item.get("status") == "completed"
        ),
        None,
    )


def record_periodic_evaluation(
    exp_dir: Path,
    policy: PeriodicFullEvaluationPolicy,
    result: dict[str, Any],
) -> None:
    state = load_periodic_evaluation_state(exp_dir, policy)
    trigger = int(result["trigger_iteration"])
    evaluations = [
        item
        for item in state.get("evaluations", [])
        if int(item.get("trigger_iteration", 0)) != trigger
    ]
    evaluations.append(result)
    state["evaluations"] = sorted(
        evaluations, key=lambda item: int(item["trigger_iteration"])
    )
    completed = [
        item for item in state["evaluations"] if item.get("status") == "completed"
    ]
    if completed:
        state["best_full_evaluation"] = max(
            completed,
            key=lambda item: (
                float(item.get("pass_rate", 0.0)),
                -int(item.get("n_exception", 0)),
                int(item.get("trigger_iteration", 0)),
            ),
        )
    save_periodic_evaluation_state(exp_dir, state)


def rollback_periodic_evaluation(exp_dir: Path, start_iteration: int) -> None:
    """Remove stale metadata and archive lineage-dependent future artifacts."""
    path = exp_dir / "periodic_full_evaluation.json"
    if not path.exists():
        return
    state = json.loads(path.read_text(encoding="utf-8"))
    stale_checkpoints = [
        item
        for item in state.get("checkpoints", [])
        if int(item.get("iteration", 0)) >= start_iteration
    ]
    stale_evaluations = [
        item
        for item in state.get("evaluations", [])
        if int(item.get("trigger_iteration", 0)) >= start_iteration
    ]
    archive_root = exp_dir / "stale_periodic_evaluation" / f"resume_from_{start_iteration:03d}"
    serial = 1
    while archive_root.exists():
        serial += 1
        archive_root = exp_dir / "stale_periodic_evaluation" / (
            f"resume_from_{start_iteration:03d}_{serial:03d}"
        )

    paths: list[Path] = []
    paths.extend(exp_dir / item["checkpoint_path"] for item in stale_checkpoints)
    paths.extend(
        exp_dir
        / "periodic_full_evaluation"
        / f"iteration_{int(item['trigger_iteration']):03d}"
        for item in stale_evaluations
    )
    existing = [item for item in paths if item.exists()]
    if existing:
        archive_root.mkdir(parents=True, exist_ok=True)
        for source in existing:
            destination = archive_root / source.name
            suffix = 1
            while destination.exists():
                suffix += 1
                destination = archive_root / f"{source.name}_{suffix:03d}"
            shutil.move(str(source), str(destination))

    state["checkpoints"] = [
        item
        for item in state.get("checkpoints", [])
        if int(item.get("iteration", 0)) < start_iteration
    ]
    state["evaluations"] = [
        item
        for item in state.get("evaluations", [])
        if int(item.get("trigger_iteration", 0)) < start_iteration
    ]
    completed = [
        item for item in state["evaluations"] if item.get("status") == "completed"
    ]
    state["best_full_evaluation"] = (
        max(
            completed,
            key=lambda item: (
                float(item.get("pass_rate", 0.0)),
                -int(item.get("n_exception", 0)),
                int(item.get("trigger_iteration", 0)),
            ),
        )
        if completed
        else None
    )
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


__all__ = [
    "PeriodicFullEvaluationPolicy",
    "build_full_evaluation_config",
    "evaluation_for_trigger",
    "load_periodic_evaluation_state",
    "record_champion_checkpoint",
    "record_periodic_evaluation",
    "rollback_periodic_evaluation",
    "select_smoothed_checkpoint",
    "workspace_fingerprint",
]
