"""Fixed task manifests and crash-safe streaming batch cursors."""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml

OFFICIAL_SPLITS = ("eval_in_distribution", "eval_out_of_distribution")


SCHEMA_VERSION = 1
PARTITIONS = ("stream", "probation", "heldout")
_EVALUATED_STATUSES = {"evaluated", "completed"}
SUPPORTED_DATASETS = {"alfworld", "terminal-bench-2", "terminal-bench-2-1"}
STREAM_ORDERS = {"manifest", "seeded_hash"}


@dataclass(frozen=True)
class ManifestTask:
    id: str
    split: str = ""
    game_file: str = ""


@dataclass(frozen=True)
class TaskManifest:
    path: Path
    sha256: str
    dataset: str
    partitions: dict[str, tuple[ManifestTask, ...]]


@dataclass(frozen=True)
class TaskReservation:
    iteration: int
    role: str
    partition: str
    tasks: tuple[ManifestTask, ...]
    cursor_before: int
    cursor_after: int
    reused: bool = False
    schedule_phase: str = "formal"
    formal_iteration: int = 0

    @property
    def terminal(self) -> bool:
        return self.role == "heldout"

    def evaluator_payload(self, manifest: TaskManifest) -> dict[str, Any]:
        return {
            "manifest_path": str(manifest.path),
            "manifest_sha256": manifest.sha256,
            "iteration": self.iteration,
            "role": self.role,
            "partition": self.partition,
            "cursor_before": self.cursor_before,
            "cursor_after": self.cursor_after,
            "schedule_phase": self.schedule_phase,
            "formal_iteration": self.formal_iteration,
            "task_ids": [task.id for task in self.tasks],
            "games": [
                {"split": task.split, "game_file": task.game_file}
                for task in self.tasks
            ],
        }


def _resolve_path(value: str, manifest_path: Path) -> Path:
    expanded = Path(os.path.expandvars(os.path.expanduser(value)))
    if not expanded.is_absolute():
        expanded = manifest_path.parent / expanded
    return expanded.resolve()


def load_task_manifest(path: Path, *, require_files: bool = True) -> TaskManifest:
    path = path.expanduser().resolve()
    raw_bytes = path.read_bytes()
    raw = yaml.safe_load(raw_bytes) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Task manifest must be a mapping: {path}")
    if int(raw.get("schema_version", 0)) != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported task manifest schema_version: {raw.get('schema_version')!r}"
        )
    dataset = str(raw.get("dataset", "alfworld")).strip().lower()
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(
            "Task manifest dataset must be one of: "
            + ", ".join(sorted(SUPPORTED_DATASETS))
        )
    raw_partitions = raw.get("partitions")
    if not isinstance(raw_partitions, dict):
        raise ValueError("Task manifest requires a partitions mapping")

    seen_ids: set[str] = set()
    seen_games: set[tuple[str, str]] = set()
    partitions: dict[str, tuple[ManifestTask, ...]] = {}
    for partition in PARTITIONS:
        items = raw_partitions.get(partition, [])
        if not isinstance(items, list) or (dataset == "alfworld" and not items):
            requirement = "a list" if dataset != "alfworld" else "a non-empty list"
            raise ValueError(
                f"Task manifest partition {partition!r} must be {requirement}"
            )
        parsed: list[ManifestTask] = []
        for index, item in enumerate(items):
            if not isinstance(item, dict):
                raise ValueError(f"{partition}[{index}] must be a mapping")
            task_id = str(item.get("id", "")).strip()
            split = str(item.get("split", "")).strip()
            game_value = str(item.get("game_file", "")).strip()
            if not task_id:
                raise ValueError(f"{partition}[{index}] requires id")
            if dataset == "alfworld":
                if not game_value:
                    raise ValueError(
                        f"{partition}[{index}] requires id and game_file"
                    )
                if split not in OFFICIAL_SPLITS:
                    raise ValueError(
                        f"Unsupported ALFWorld split for {task_id}: {split!r}"
                    )
                game_path = _resolve_path(game_value, path)
                if require_files and not game_path.is_file():
                    raise FileNotFoundError(
                        f"Manifest task file is missing: {game_path}"
                    )
                game_key = (split, str(game_path))
                resolved_game = str(game_path)
            else:
                game_key = (dataset, task_id)
                resolved_game = ""
            if task_id in seen_ids:
                raise ValueError(f"Duplicate task id across manifest partitions: {task_id}")
            if game_key in seen_games:
                raise ValueError(
                    "Task appears in more than one manifest partition: "
                    f"{resolved_game or task_id}"
                )
            seen_ids.add(task_id)
            seen_games.add(game_key)
            parsed.append(ManifestTask(task_id, split, resolved_game))
        partitions[partition] = tuple(parsed)
    return TaskManifest(
        path=path,
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
        dataset=dataset,
        partitions=partitions,
    )


class TaskBatchScheduler:
    """Persist exact iteration reservations before evaluation starts.

    Stream reservations advance the cursor immediately.  A crash/retry of the
    same iteration therefore reuses the same task IDs instead of silently
    consuming another batch.  Explicit experiment rollback rewinds reservations.
    """

    def __init__(self, exp_dir: Path, raw_config: dict[str, Any], *, project_dir: Path):
        self.exp_dir = exp_dir
        self.state_path = exp_dir / "task_schedule.json"
        manifest_value = raw_config.get("manifest_path")
        if not manifest_value:
            raise ValueError("task_schedule.manifest_path is required")
        manifest_path = Path(os.path.expandvars(os.path.expanduser(str(manifest_value))))
        if not manifest_path.is_absolute():
            manifest_path = project_dir / manifest_path
        self.manifest = load_task_manifest(manifest_path)
        self.batch_size = int(raw_config.get("batch_size", 20))
        raw_seed = raw_config.get("seed")
        self.schedule_seed = "" if raw_seed is None else str(raw_seed)
        raw_stream_order = raw_config.get("stream_order")
        if raw_stream_order is None:
            # Preserve the scheduler's original behavior unless a protocol
            # explicitly asks to replay the manifest order used by legacy AHE.
            self.stream_order = (
                "seeded_hash" if self.schedule_seed else "manifest"
            )
        else:
            self.stream_order = str(raw_stream_order).strip().lower()
        if self.stream_order not in STREAM_ORDERS:
            raise ValueError(
                "task_schedule.stream_order must be one of: "
                + ", ".join(sorted(STREAM_ORDERS))
            )
        self.cyclic_stream = bool(raw_config.get("cyclic_stream", False))
        self.probation_batch_size = int(
            raw_config.get("probation_batch_size", len(self.manifest.partitions["probation"]))
        )
        self.heldout_batch_size = int(
            raw_config.get("heldout_batch_size", len(self.manifest.partitions["heldout"]))
        )
        self.heldout_after_stream = bool(raw_config.get("heldout_after_stream", True))
        if self.batch_size < 1:
            raise ValueError("task_schedule.batch_size must be >= 1")
        if (
            not self.cyclic_stream
            and len(self.manifest.partitions["stream"]) % self.batch_size
        ):
            raise ValueError(
                "The stream partition length must be divisible by "
                f"batch_size={self.batch_size}"
            )
        if not self.cyclic_stream:
            for name, size in (
                ("probation_batch_size", self.probation_batch_size),
                ("heldout_batch_size", self.heldout_batch_size),
            ):
                if size < 1:
                    raise ValueError(f"{name} must be >= 1")
            if self.probation_batch_size > len(self.manifest.partitions["probation"]):
                raise ValueError("probation_batch_size exceeds the probation partition")
            if self.heldout_batch_size > len(self.manifest.partitions["heldout"]):
                raise ValueError("heldout_batch_size exceeds the heldout partition")
        self.state = self._load_state()

    def _new_state(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "manifest_path": str(self.manifest.path),
            "manifest_sha256": self.manifest.sha256,
            "batch_size": self.batch_size,
            "schedule_seed": self.schedule_seed,
            "stream_order": self.stream_order,
            "probation_batch_size": self.probation_batch_size,
            "heldout_batch_size": self.heldout_batch_size,
            "heldout_after_stream": self.heldout_after_stream,
            "cyclic_stream": self.cyclic_stream,
            "stream_epoch": 0,
            "stream_cursor": 0,
            "selection_epoch": 0,
            "selection_cursor": 0,
            "probation_baseline": None,
            "probation_baseline_history": [],
            "reservations": {},
        }

    def _load_state(self) -> dict[str, Any]:
        if not self.state_path.exists():
            state = self._new_state()
            self._save(state)
            return state
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        if state.get("manifest_sha256") != self.manifest.sha256:
            raise RuntimeError(
                "Task manifest changed after the experiment started; use a new "
                "experiment or restore the pinned manifest"
            )
        if int(state.get("batch_size", 0)) != self.batch_size:
            raise RuntimeError("task_schedule.batch_size changed after the experiment started")
        if str(state.get("schedule_seed", "")) != self.schedule_seed:
            raise RuntimeError(
                "task_schedule.seed changed after the experiment started"
            )
        if "stream_order" not in state:
            legacy_stream_order = (
                "seeded_hash"
                if str(state.get("schedule_seed", ""))
                else "manifest"
            )
            if (
                self.stream_order != legacy_stream_order
                and (state.get("reservations", {}) or {})
            ):
                raise RuntimeError(
                    "task_schedule.stream_order changed after the experiment "
                    f"started: {legacy_stream_order!r} -> "
                    f"{self.stream_order!r}"
                )
            state["stream_order"] = self.stream_order
            self._save(state)
        pinned_values = {
            "stream_order": self.stream_order,
            "probation_batch_size": self.probation_batch_size,
            "heldout_batch_size": self.heldout_batch_size,
            "heldout_after_stream": self.heldout_after_stream,
            "cyclic_stream": self.cyclic_stream,
        }
        changed = [
            key
            for key, value in pinned_values.items()
            if key in state and state[key] != value
        ]
        if changed:
            raise RuntimeError(
                "task_schedule settings changed after the experiment started: "
                + ", ".join(changed)
            )
        if any(key not in state for key in pinned_values):
            state.update(pinned_values)
            self._save(state)
        if "selection_cursor" not in state or "selection_epoch" not in state:
            state.setdefault("selection_cursor", 0)
            state.setdefault("selection_epoch", 0)
            self._save(state)
        return state

    def _ordered_stream(self) -> tuple[ManifestTask, ...]:
        stream = self.manifest.partitions["stream"]
        if self.stream_order == "manifest" or not self.schedule_seed:
            return stream
        return tuple(
            sorted(
                stream,
                key=lambda task: (
                    hashlib.sha256(
                        f"{self.schedule_seed}:{task.id}".encode("utf-8")
                    ).hexdigest(),
                    task.id,
                ),
            )
        )

    def _save(self, state: dict[str, Any] | None = None) -> None:
        if state is not None:
            self.state = state
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.state_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.state_path)

    @property
    def probation_baseline_stats(self) -> dict[str, Any] | None:
        baseline = self.state.get("probation_baseline") or {}
        stats = baseline.get("stats")
        return dict(stats) if isinstance(stats, dict) else None

    def reservation_for(self, iteration: int) -> TaskReservation | None:
        raw = self.state.get("reservations", {}).get(str(iteration))
        if not raw:
            return None
        by_id = {
            task.id: task
            for tasks in self.manifest.partitions.values()
            for task in tasks
        }
        try:
            tasks = tuple(by_id[task_id] for task_id in raw["task_ids"])
        except KeyError as exc:
            raise RuntimeError(f"Reserved task disappeared from pinned manifest: {exc}") from exc
        return TaskReservation(
            iteration=iteration,
            role=raw["role"],
            partition=raw["partition"],
            tasks=tasks,
            cursor_before=int(raw.get("cursor_before", 0)),
            cursor_after=int(raw.get("cursor_after", 0)),
            reused=True,
            schedule_phase=str(raw.get("schedule_phase", "formal")),
            formal_iteration=int(raw.get("formal_iteration", 0)),
        )

    def completed_job_for(self, iteration: int) -> Path | None:
        raw = self.state.get("reservations", {}).get(str(iteration)) or {}
        if raw.get("status") != "completed" or not raw.get("job_dir"):
            return None
        path = Path(raw["job_dir"])
        return path if path.is_dir() else None

    def evaluated_result_for(
        self, iteration: int
    ) -> tuple[Path, dict[str, Any]] | None:
        """Return a durable evaluation that may still need finalization.

        Held-out evaluation and terminal artifact publication are deliberately
        separate transactions.  A resumed terminal iteration can therefore
        reuse the expensive evaluation while retrying only result publication.
        """
        raw = self.state.get("reservations", {}).get(str(iteration)) or {}
        if raw.get("status") not in _EVALUATED_STATUSES:
            return None
        if not raw.get("job_dir") or not isinstance(raw.get("stats"), dict):
            return None
        path = Path(raw["job_dir"])
        if not path.is_dir():
            return None
        return path, dict(raw["stats"])

    def reserve(
        self,
        iteration: int,
        *,
        active_candidate: bool,
        selection_batch_size: int | None = None,
        selection_probe_key: str | None = None,
        formal_iteration: int = 0,
    ) -> TaskReservation:
        existing = self.reservation_for(iteration)
        if existing is not None:
            return existing
        selecting = selection_batch_size is not None
        if selecting and selection_batch_size < 1:
            raise ValueError("selection_batch_size must be >= 1")
        if selecting and not self.cyclic_stream:
            raise ValueError("selection_batch_size requires cyclic_stream=true")
        schedule_phase = "selection" if selecting else "formal"
        if selecting and formal_iteration:
            raise ValueError("selection reservations must use formal_iteration=0")
        if not selecting and formal_iteration < 0:
            raise ValueError("formal_iteration must be >= 0")
        cursor_key = "selection_cursor" if selecting else "stream_cursor"
        epoch_key = "selection_epoch" if selecting else "stream_epoch"
        cursor = int(self.state.get(cursor_key, 0))
        if self.cyclic_stream:
            stream = self._ordered_stream()
            if selecting and selection_probe_key:
                # Every leaf gets a deterministic random four-task sample from
                # the same preregistered seed, without perturbing formal order.
                stream = tuple(
                    sorted(
                        stream,
                        key=lambda task: (
                            hashlib.sha256(
                                (
                                    f"{self.schedule_seed}:"
                                    f"{selection_probe_key}:{task.id}"
                                ).encode("utf-8")
                            ).hexdigest(),
                            task.id,
                        ),
                    )
                )
            if not stream:
                raise StopIteration("Cyclic stream partition is empty")
            cursor %= len(stream)
            role = (
                "probation_baseline"
                if self.probation_baseline_stats is None
                else "stream"
            )
            partition = "stream"
            batch_size = selection_batch_size or self.batch_size
            tasks = tuple(
                stream[(cursor + offset) % len(stream)]
                for offset in range(batch_size)
            )
            absolute_after = cursor + batch_size
            completed_epochs, cursor_after = divmod(absolute_after, len(stream))
            if completed_epochs:
                self.state[epoch_key] = int(
                    self.state.get(epoch_key, 0)
                ) + completed_epochs
        elif self.probation_baseline_stats is None:
            role = "probation_baseline"
            partition = "probation"
            tasks = self.manifest.partitions[partition][: self.probation_batch_size]
            cursor_after = cursor
        elif active_candidate:
            role = partition = "probation"
            tasks = self.manifest.partitions[partition][: self.probation_batch_size]
            cursor_after = cursor
        elif cursor < len(self.manifest.partitions["stream"]):
            role = partition = "stream"
            tasks = self.manifest.partitions[partition][cursor : cursor + self.batch_size]
            cursor_after = cursor + self.batch_size
        elif self.heldout_after_stream:
            heldout_reservations = [
                (key, item)
                for key, item in self.state.get("reservations", {}).items()
                if item.get("partition") == "heldout"
            ]
            if heldout_reservations:
                if any(
                    item.get("status") == "completed"
                    for _, item in heldout_reservations
                ):
                    raise StopIteration("Held-out partition is already complete")
                heldout_iteration = heldout_reservations[0][0]
                raise RuntimeError(
                    "Held-out finalization is pending at iteration "
                    f"{heldout_iteration}; resume that iteration"
                )
            role = partition = "heldout"
            tasks = self.manifest.partitions[partition][: self.heldout_batch_size]
            cursor_after = cursor
        else:
            raise StopIteration("Stream partition is exhausted")
        reservation = TaskReservation(
            iteration,
            role,
            partition,
            tuple(tasks),
            cursor,
            cursor_after,
            False,
            schedule_phase,
            formal_iteration,
        )
        self.state.setdefault("reservations", {})[str(iteration)] = {
            "role": role,
            "partition": partition,
            "task_ids": [task.id for task in tasks],
            "cursor_before": cursor,
            "cursor_after": cursor_after,
            "stream_epoch": int(self.state.get("stream_epoch", 0)),
            "selection_epoch": int(self.state.get("selection_epoch", 0)),
            "schedule_phase": schedule_phase,
            "formal_iteration": formal_iteration,
            "schedule_seed": self.schedule_seed,
            "selection_probe_key": selection_probe_key,
            "status": "reserved",
        }
        self.state[cursor_key] = cursor_after
        self._save()
        return reservation

    def mark_evaluated(
        self, reservation: TaskReservation, job_dir: Path, stats: dict[str, Any]
    ) -> None:
        raw = self.state["reservations"][str(reservation.iteration)]
        raw["status"] = "evaluated"
        raw["job_dir"] = str(job_dir.resolve())
        # Stats are already JSON-safe at the evaluator boundary.  Persist the
        # complete payload so terminal finalization can be replayed exactly.
        raw["stats"] = json.loads(json.dumps(stats, ensure_ascii=False))
        self._save()

    def mark_completed(
        self, reservation: TaskReservation, job_dir: Path, stats: dict[str, Any]
    ) -> None:
        raw = self.state["reservations"][str(reservation.iteration)]
        if raw.get("status") != "evaluated":
            self.mark_evaluated(reservation, job_dir, stats)
            raw = self.state["reservations"][str(reservation.iteration)]
        raw["status"] = "completed"
        self._save()

    def record_probation_baseline(
        self, reservation: TaskReservation, stats: dict[str, Any], *, source: str
    ) -> None:
        if reservation.partition != "probation" and not self.cyclic_stream:
            raise ValueError("A probation baseline must come from the probation partition")
        baseline = {
            "iteration": reservation.iteration,
            "source": source,
            "task_ids": [task.id for task in reservation.tasks],
            "stats": {
                "pass_rate": float(stats["pass_rate"]),
                "n_exception": int(stats.get("n_exception", 0)),
                "task_results": dict(stats.get("task_results", {})),
            },
        }
        self.state["probation_baseline"] = baseline
        history = self.state.setdefault("probation_baseline_history", [])
        history[:] = [
            item
            for item in history
            if int(item.get("iteration", 0)) != reservation.iteration
        ]
        history.append(baseline)
        self._save()


def _load_schedule_state(exp_dir: Path) -> dict[str, Any]:
    state_path = Path(exp_dir) / "task_schedule.json"
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Task schedule state is unreadable: {state_path}: {exc}"
        ) from exc
    if not isinstance(state, dict):
        raise RuntimeError(f"Task schedule state is not an object: {state_path}")
    return state


def formal_task_ids(exp_dir: Path) -> dict[int, tuple[str, ...]]:
    """Return persisted formal batches keyed by their formal iteration."""
    state = _load_schedule_state(exp_dir)
    result: dict[int, tuple[str, ...]] = {}
    for raw in (state.get("reservations", {}) or {}).values():
        if raw.get("schedule_phase", "formal") != "formal":
            continue
        formal_iteration = int(raw.get("formal_iteration", 0))
        if formal_iteration <= 0:
            continue
        if formal_iteration in result:
            raise RuntimeError(
                f"Duplicate formal iteration {formal_iteration} in {exp_dir}"
            )
        result[formal_iteration] = tuple(str(item) for item in raw["task_ids"])
    return dict(sorted(result.items()))


def assert_matching_formal_task_ids(exp_dirs: Iterable[Path]) -> None:
    """Fail closed unless experiment schedules are pairwise comparable."""
    paths = [Path(path) for path in exp_dirs]
    if len(paths) < 2:
        raise ValueError("At least two experiment directories are required")
    states = [_load_schedule_state(path) for path in paths]
    reference_seed = str(states[0].get("schedule_seed", ""))
    reference_manifest = str(states[0].get("manifest_sha256", ""))
    reference_stream_order = str(
        states[0].get(
            "stream_order",
            "seeded_hash" if reference_seed else "manifest",
        )
    )
    for path, state in zip(paths[1:], states[1:]):
        seed = str(state.get("schedule_seed", ""))
        if seed != reference_seed:
            raise RuntimeError(
                "Formal task schedule seed mismatch: "
                f"{paths[0]}={reference_seed!r}, {path}={seed!r}"
            )
        manifest = str(state.get("manifest_sha256", ""))
        if manifest != reference_manifest:
            raise RuntimeError(
                "Formal task manifest SHA256 mismatch: "
                f"{paths[0]}={reference_manifest}, {path}={manifest}"
            )
        stream_order = str(
            state.get(
                "stream_order",
                "seeded_hash" if seed else "manifest",
            )
        )
        if stream_order != reference_stream_order:
            raise RuntimeError(
                "Formal task stream order mismatch: "
                f"{paths[0]}={reference_stream_order!r}, "
                f"{path}={stream_order!r}"
            )
    reference = formal_task_ids(paths[0])
    for path in paths[1:]:
        observed = formal_task_ids(path)
        if observed != reference:
            all_iterations = sorted(set(reference) | set(observed))
            mismatch = next(
                iteration
                for iteration in all_iterations
                if reference.get(iteration) != observed.get(iteration)
            )
            raise RuntimeError(
                "Formal task IDs mismatch at formal iteration "
                f"{mismatch}: {paths[0]}={reference.get(mismatch)}, "
                f"{path}={observed.get(mismatch)}"
            )


def rollback_task_schedule(
    exp_dir: Path,
    start_iteration: int,
    *,
    preserve_start_reservation: bool = False,
) -> None:
    state_path = exp_dir / "task_schedule.json"
    if not state_path.exists():
        return
    state = json.loads(state_path.read_text(encoding="utf-8"))
    reservations = state.get("reservations", {}) or {}
    retained = {
        key: value
        for key, value in reservations.items()
        if int(key) < start_iteration
        or (
            preserve_start_reservation
            and int(key) == start_iteration
            and value.get("status") in _EVALUATED_STATUSES
        )
    }
    state["reservations"] = retained
    stream_reservations = [
        (int(key), value)
        for key, value in retained.items()
        if value.get("partition") == "stream"
        and value.get("schedule_phase", "formal") == "formal"
    ]
    if state.get("cyclic_stream") and stream_reservations:
        latest = max(stream_reservations, key=lambda item: item[0])[1]
        state["stream_cursor"] = int(latest.get("cursor_after", 0))
        state["stream_epoch"] = int(latest.get("stream_epoch", 0))
    else:
        state["stream_cursor"] = max(
            (
                int(value.get("cursor_after", 0))
                for _, value in stream_reservations
            ),
            default=0,
        )
        if state.get("cyclic_stream"):
            state["stream_epoch"] = 0
    selection_reservations = [
        (int(key), value)
        for key, value in retained.items()
        if value.get("partition") == "stream"
        and value.get("schedule_phase") == "selection"
    ]
    if state.get("cyclic_stream") and selection_reservations:
        latest_selection = max(
            selection_reservations, key=lambda item: item[0]
        )[1]
        state["selection_cursor"] = int(
            latest_selection.get("cursor_after", 0)
        )
        state["selection_epoch"] = int(
            latest_selection.get("selection_epoch", 0)
        )
    else:
        state["selection_cursor"] = 0
        state["selection_epoch"] = 0
    history = [
        item
        for item in state.get("probation_baseline_history", [])
        if int(item.get("iteration", 0)) < start_iteration
    ]
    state["probation_baseline_history"] = history
    state["probation_baseline"] = history[-1] if history else None
    temporary = state_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(state_path)

