"""Dynamic write boundary for atomic Harness evolution.

The Evolve agent edits any coherent subset of the current boundary ``B_t``.
After the candidate is checked, one read-only boundary review may add frozen
leaves to probation.  The controller is deliberately simpler than the agent:
it immediately removes leaves involved in a Harness crash and periodically
contracts leaves with negative paired evidence. A configured window requires
repeated distinct candidate failures; inactivity is not failure.

Boundary movement only grants or revokes future write permission.  Harness
content is always owned by the Champion/Challenger stability controller.
"""

from __future__ import annotations

import fnmatch
import difflib
import hashlib
import json
import math
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from .leaves import (
    AtomicLeaf,
    ComponentKind,
    LeafChange,
    LeafChangeKind,
    LeafMutability,
    ProbeUnit,
    build_probe_units,
    classify_component,
    creation_leaf_id,
    dependency_closed_leaf_ids,
    is_creation_leaf_id,
)
from .boundary import changed_paths, snapshot_workspace
from .free_selection import validate_free_selection_artifact


_FINAL_CANDIDATE_STATUSES = {"champion", "retained", "rejected", "rolled_back"}


@dataclass(frozen=True)
class DynamicBoundaryPolicy:
    enabled: bool = False
    update_interval_stream_batches: int = 3
    max_expand_per_update: int = 2
    inactivity_penalty_updates: int | None = None
    contract_score_threshold: int = 0
    max_contract_per_update: int = 2
    cooldown_updates: int = 2
    max_probation_updates: int | None = 2
    contraction_window: int | None = None
    contraction_min_failures: int = 1
    crash_penalty: int = 2
    reject_duplicate_candidates: bool = True
    seed_fraction: float | None = None
    seed_random_seed: str = "0"
    include_long_term_memory: bool = True
    include_memory_policies: bool = True
    include_conservative_tool_guidance: bool = True
    seed_leaf_ids: tuple[str, ...] = ()
    seed_patterns: tuple[str, ...] = ()
    initial_boundary_mode: str = "random"
    initial_boundary_replay_artifact: str | None = None
    post_selection_boundary_mode: str = "dynamic"
    two_stage_enabled: bool = False
    exploration_stream_batches: int = 10
    exploration_max_stream_batches: int = 20
    exploration_target_fraction: float = 1.0
    exploration_frontier_size: int = 3
    selection_probe_task_count: int = 20
    selection_wave_size: int = 1
    selection_probe_unit_ids: tuple[str, ...] = ()
    final_min_successful_uses: int = 1
    final_score_threshold: int = 0
    final_min_leaves: int = 1

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "DynamicBoundaryPolicy":
        control = config.get("evolution_control", {}) or {}
        raw = control.get("dynamic_boundary", {}) or {}
        seed = raw.get("seed", {}) or {}
        initial_boundary = raw.get("initial_boundary", {}) or {}
        two_stage = raw.get("two_stage", {}) or {}
        selection = initial_boundary.get("selection", {}) or two_stage
        legacy_two_stage = bool(two_stage.get("enabled", False))
        initial_boundary_mode = str(
            initial_boundary.get(
                "mode", "selected" if legacy_two_stage else "random"
            )
        ).strip().lower()
        if initial_boundary_mode not in {"random", "selected", "replay", "manual"}:
            raise ValueError(
                "dynamic_boundary.initial_boundary.mode must be random, selected, "
                "replay, or manual"
            )
        replay_artifact = initial_boundary.get("replay_artifact")
        if initial_boundary_mode == "replay" and not replay_artifact:
            raise ValueError(
                "dynamic_boundary.initial_boundary.replay_artifact is required "
                "for replay mode"
            )
        post_selection_boundary_mode = str(
            raw.get(
                "mode",
                "fixed" if legacy_two_stage else "dynamic",
            )
        ).strip().lower()
        if post_selection_boundary_mode not in {"dynamic", "fixed"}:
            raise ValueError("dynamic_boundary.mode must be dynamic or fixed")
        raw_seed_fraction = seed.get("fraction")
        seed_fraction = (
            None if raw_seed_fraction is None else float(raw_seed_fraction)
        )
        if seed_fraction is not None and not 0.0 <= seed_fraction <= 1.0:
            raise ValueError("dynamic_boundary.seed.fraction must be in [0, 1]")
        exploration_stream_batches = max(
            1, int(selection.get("exploration_stream_batches", 1))
        )
        exploration_max_stream_batches = max(
            exploration_stream_batches,
            int(selection.get("exploration_max_stream_batches", 1000)),
        )
        exploration_target_fraction = float(
            selection.get("exploration_target_fraction", 1.0)
        )
        if not 0.0 <= exploration_target_fraction <= 1.0:
            raise ValueError(
                "dynamic_boundary.two_stage.exploration_target_fraction must "
                "be in [0, 1]"
            )
        if initial_boundary_mode == "selected" and exploration_target_fraction != 1.0:
            raise ValueError(
                "selected initial-boundary discovery requires full leaf coverage "
                "(exploration_target_fraction=1.0)"
            )
        evaluation = config.get("evaluation", {}) or {}
        task_schedule = (
            (evaluation.get("harbor", {}) or {}).get("task_schedule", {})
            or (evaluation.get("alfworld", {}) or {}).get("task_schedule", {})
            or {}
        )
        normal_batch_size = int(task_schedule.get("batch_size", 20))
        selection_probe_task_count = int(
            selection.get("probe_task_count", normal_batch_size)
        )
        if selection_probe_task_count < 1:
            raise ValueError(
                "dynamic_boundary.initial_boundary.selection.probe_task_count "
                "must be >= 1"
            )
        contraction_window = raw.get("contraction_window")
        if contraction_window is not None:
            contraction_window = int(contraction_window)
            if contraction_window < 1:
                raise ValueError("dynamic_boundary.contraction_window must be positive or null")
        contraction_min_failures = int(raw.get("contraction_min_failures", 1))
        if contraction_min_failures < 1 or (
            contraction_window is not None and contraction_min_failures > contraction_window
        ):
            raise ValueError("dynamic_boundary.contraction_min_failures must fit the contraction window")
        return cls(
            enabled=bool(control.get("enabled", False) and raw.get("enabled", False)),
            update_interval_stream_batches=max(
                1, int(raw.get("update_interval_stream_batches", 3))
            ),
            max_expand_per_update=max(0, int(raw.get("max_expand_per_update", 2))),
            inactivity_penalty_updates=(
                None if raw.get("inactivity_penalty_updates") is None
                else max(1, int(raw["inactivity_penalty_updates"]))
            ),
            contract_score_threshold=int(raw.get("contract_score_threshold", 0)),
            max_contract_per_update=max(
                0, int(raw.get("max_contract_per_update", 2))
            ),
            cooldown_updates=max(0, int(raw.get("cooldown_updates", 2))),
            max_probation_updates=max(
                1, int(raw.get("max_probation_updates", 2))
            ) if raw.get("max_probation_updates", 2) is not None else None,
            contraction_window=contraction_window,
            contraction_min_failures=contraction_min_failures,
            crash_penalty=max(1, int(raw.get("crash_penalty", 2))),
            reject_duplicate_candidates=bool(
                raw.get("reject_duplicate_candidates", True)
            ),
            seed_fraction=seed_fraction,
            seed_random_seed=str(seed.get("random_seed", "0")),
            include_long_term_memory=bool(
                seed.get("include_long_term_memory", True)
            ),
            include_memory_policies=bool(seed.get("include_memory_policies", True)),
            include_conservative_tool_guidance=bool(
                seed.get("include_conservative_tool_guidance", True)
            ),
            seed_leaf_ids=tuple(str(item) for item in seed.get("leaf_ids", []) or []),
            seed_patterns=tuple(str(item) for item in seed.get("patterns", []) or []),
            initial_boundary_mode=initial_boundary_mode,
            initial_boundary_replay_artifact=(
                None if replay_artifact is None else str(replay_artifact)
            ),
            post_selection_boundary_mode=post_selection_boundary_mode,
            two_stage_enabled=initial_boundary_mode == "selected",
            exploration_stream_batches=exploration_stream_batches,
            exploration_max_stream_batches=exploration_max_stream_batches,
            exploration_target_fraction=exploration_target_fraction,
            exploration_frontier_size=max(
                1,
                int(
                    selection.get(
                        "exploration_frontier_size",
                        raw.get("max_expand_per_update", 2),
                    )
                ),
            ),
            selection_probe_task_count=selection_probe_task_count,
            selection_wave_size=max(1, int(selection.get("wave_size", 1))),
            selection_probe_unit_ids=tuple(
                str(item)
                for item in selection.get("probe_unit_ids", []) or []
            ),
            final_min_successful_uses=max(
                0, int(selection.get("final_min_successful_uses", 1))
            ),
            final_score_threshold=int(selection.get("final_score_threshold", 1)),
            final_min_leaves=max(0, int(selection.get("final_min_leaves", 0))),
        )


def _empty_evidence() -> dict[str, Any]:
    return {
        # Legacy totals remain auditable. Windowed contraction uses paired_trials
        # and never confuses inactivity decay with a failed validation.
        "score": 0,
        "validated_outcome_score": 0,
        "paired_trials": [],
        "inactivity_penalty": 0,
        "last_touched_batch": 0,
        "last_effective_batch": 0,
        "successful_uses": 0,
        "failed_uses": 0,
        "crash_count": 0,
        "inactivity_updates": 0,
        "last_inactivity_penalty_update": 0,
        "cooldown_until_update": 0,
        "probationary_since_update": None,
        "probationary_since_iteration": None,
    }


class DynamicBoundaryController:
    """Persist and evolve the set of leaves that Evolve may modify."""

    schema_version = "0.7"
    seed_profile_version = 2

    def __init__(self, config: dict[str, Any], exp_dir: Path):
        self.policy = DynamicBoundaryPolicy.from_config(config)
        self.selection_probe_worker = bool(
            config.get("_selection_probe_worker", False)
        )
        self.exp_dir = exp_dir
        self.path = exp_dir / "modification_boundary_state.json"
        self.state = self._load()

    @property
    def enabled(self) -> bool:
        return self.policy.enabled

    @property
    def phase(self) -> str:
        if not self.policy.two_stage_enabled:
            return "harness_evolution"
        return str(self.state.get("phase", "boundary_selection"))

    @property
    def selecting_initial_boundary(self) -> bool:
        return self.phase == "boundary_selection"

    @property
    def boundary_is_frozen(self) -> bool:
        return (
            self.phase == "harness_evolution"
            and self.policy.post_selection_boundary_mode == "fixed"
        )

    @property
    def should_run_boundary_review(self) -> bool:
        return (
            self.enabled
            and self.phase == "harness_evolution"
            and not self.boundary_is_frozen
        )

    @property
    def editable_leaf_ids(self) -> set[str]:
        if not self.enabled:
            return set()
        return self.global_editable_leaf_ids

    @property
    def global_editable_leaf_ids(self) -> set[str]:
        if not self.enabled:
            return set()
        if self.boundary_is_frozen:
            return set(self.state.get("locked_leaf_ids", []))
        return set(self.state.get("active_leaf_ids", [])) | set(
            self.state.get("probationary_leaf_ids", [])
        )

    def _load(self) -> dict[str, Any]:
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
                if self.enabled:
                    raise RuntimeError(
                        f"Dynamic boundary state is unreadable: {self.path}: {exc}"
                    ) from exc
                raw = None
            if isinstance(raw, dict):
                state = self._default_state()
                state.update(raw)
                if "seed_profile_version" not in raw:
                    state["seed_profile_version"] = 1
                self._migrate_loaded_state(state)
                state["schema_version"] = self.schema_version
                self._validate_state(state)
                return state
            if self.enabled:
                raise RuntimeError(
                    f"Dynamic boundary state must be a JSON object: {self.path}"
                )
        return self._default_state()

    def _migrate_loaded_state(self, state: dict[str, Any]) -> None:
        """Add causal score and iteration-age fields to pre-0.5 state.

        Legacy ``score`` mixed validation outcomes with inactivity decay. A
        negative score without any recorded failure/crash can only be decay,
        so that case is migrated losslessly. Ambiguous legacy scores are kept
        as validation evidence rather than rewritten speculatively.

        Legacy probation age was measured in sparse boundary updates. Recover
        the admission iteration from history when possible; otherwise start a
        fresh bounded lease at the most recently prepared stream iteration.
        This avoids both immediate expiry and indefinite legacy probation.
        """
        evidence = state.setdefault("evidence", {})
        probationary = set(state.get("probationary_leaf_ids", []))
        admission_iterations: dict[str, int] = {}
        for event in state.get("history", []):
            if event.get("event") != "agent_boundary_review":
                continue
            try:
                event_iteration = int(event.get("iteration"))
            except (TypeError, ValueError):
                continue
            for leaf_id in event.get("admitted_leaf_ids", []) or []:
                admission_iterations[str(leaf_id)] = event_iteration
        prepared_iterations = []
        for raw_iteration in (state.get("prepared_stream_iterations", {}) or {}):
            try:
                prepared_iterations.append(int(raw_iteration))
            except (TypeError, ValueError):
                continue
        fallback_iteration = max(prepared_iterations, default=0)

        if self.policy.two_stage_enabled:
            if state.get("phase") == "boundary_exploration":
                state["phase"] = "boundary_selection"
            state.setdefault("phase", "boundary_selection")
            state.setdefault("locked_leaf_ids", [])
            state.setdefault("selected_initial_leaf_ids", [])
            state.setdefault("phase_transition", None)
            state.setdefault("exploration_exposed_leaf_ids", [])
            state.setdefault("exploration_tested_leaf_ids", [])
            state.setdefault("selection_outcomes", {})
            state.setdefault("permanently_locked_leaf_ids", [])
            state.setdefault("active_probe_unit_id", None)
            state.setdefault("active_probe_primary_leaf_id", None)
            state.setdefault("active_probe_unit_leaf_ids", [])
            state.setdefault("exploration_exposed_probe_unit_ids", [])
            state.setdefault("exploration_tested_probe_unit_ids", [])
            state.setdefault("probe_unit_outcomes", {})
        else:
            state["phase"] = "harness_evolution"
            if self.policy.post_selection_boundary_mode == "dynamic":
                state["locked_leaf_ids"] = []
            else:
                state.setdefault("locked_leaf_ids", [])
            state.setdefault("selected_initial_leaf_ids", [])
            state["phase_transition"] = None
            state["exploration_exposed_leaf_ids"] = []
            state["exploration_tested_leaf_ids"] = []
            state["selection_outcomes"] = {}
            state.setdefault("permanently_locked_leaf_ids", [])

        for leaf_id, raw_item in list(evidence.items()):
            if not isinstance(raw_item, dict):
                raw_item = {}
                evidence[leaf_id] = raw_item
            legacy_score = int(raw_item.get("score", 0))
            if "validated_outcome_score" not in raw_item:
                has_recorded_failure = bool(
                    int(raw_item.get("failed_uses", 0))
                    or int(raw_item.get("crash_count", 0))
                )
                if legacy_score < 0 and not has_recorded_failure:
                    raw_item["validated_outcome_score"] = 0
                    raw_item["inactivity_penalty"] = -legacy_score
                else:
                    raw_item["validated_outcome_score"] = legacy_score
                    raw_item["inactivity_penalty"] = 0
            else:
                raw_item.setdefault("inactivity_penalty", 0)
            # Lifetime counters cannot reconstruct distinct recent trials.
            # Old runs need fresh observations before windowed contraction.
            raw_item.setdefault("paired_trials", [])
            if leaf_id in probationary and raw_item.get(
                "probationary_since_iteration"
            ) is None:
                raw_item["probationary_since_iteration"] = admission_iterations.get(
                    str(leaf_id), fallback_iteration
                )
            else:
                raw_item.setdefault("probationary_since_iteration", None)
            self._refresh_effective_score(raw_item)

    @staticmethod
    def _refresh_effective_score(item: dict[str, Any]) -> None:
        item["score"] = int(item.get("validated_outcome_score", 0)) - int(
            item.get("inactivity_penalty", 0)
        )

    def _default_state(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "seed_profile_version": self.seed_profile_version,
            "initialized": False,
            "phase": (
                "boundary_selection"
                if self.policy.two_stage_enabled
                else "harness_evolution"
            ),
            "locked_leaf_ids": [],
            "selected_initial_leaf_ids": [],
            "phase_transition": None,
            "exploration_exposed_leaf_ids": [],
            "exploration_tested_leaf_ids": [],
            "selection_outcomes": {},
            "permanently_locked_leaf_ids": [],
            "active_probe_unit_id": None,
            "active_probe_primary_leaf_id": None,
            "active_probe_unit_leaf_ids": [],
            "exploration_exposed_probe_unit_ids": [],
            "exploration_tested_probe_unit_ids": [],
            "probe_unit_outcomes": {},
            "active_leaf_ids": [],
            "probationary_leaf_ids": [],
            "evidence": {},
            "candidate_leaves": {},
            "candidate_fingerprints": {},
            "fingerprint_outcomes": {},
            "processed_candidate_outcomes": {},
            "admission_evidence_version": 0,
            "stream_batches_seen": 0,
            "formal_stream_batches_seen": 0,
            "boundary_updates": 0,
            "last_update_stream_batch": 0,
            "prepared_stream_iterations": {},
            "prepared_formal_iterations": {},
            "finalized_stream_iterations": [],
            "history": [],
        }

    @staticmethod
    def _validate_state(state: dict[str, Any]) -> None:
        for field in (
            "active_leaf_ids",
            "probationary_leaf_ids",
            "finalized_stream_iterations",
            "history",
            "exploration_exposed_leaf_ids",
            "exploration_tested_leaf_ids",
            "permanently_locked_leaf_ids",
            "active_probe_unit_leaf_ids",
            "exploration_exposed_probe_unit_ids",
            "exploration_tested_probe_unit_ids",
        ):
            if not isinstance(state.get(field), list):
                raise RuntimeError(
                    f"Dynamic boundary state field {field!r} must be a list"
                )
        for field in (
            "evidence",
            "candidate_leaves",
            "candidate_fingerprints",
            "fingerprint_outcomes",
            "processed_candidate_outcomes",
            "prepared_stream_iterations",
            "prepared_formal_iterations",
            "selection_outcomes",
            "probe_unit_outcomes",
        ):
            if not isinstance(state.get(field), dict):
                raise RuntimeError(
                    f"Dynamic boundary state field {field!r} must be an object"
                )
        if not isinstance(state.get("locked_leaf_ids", []), list):
            raise RuntimeError(
                "Dynamic boundary state field 'locked_leaf_ids' must be a list"
            )
        if not isinstance(state.get("selected_initial_leaf_ids", []), list):
            raise RuntimeError(
                "Dynamic boundary state field 'selected_initial_leaf_ids' must be a list"
            )
        overlap = set(state["active_leaf_ids"]) & set(
            state["probationary_leaf_ids"]
        )
        if overlap:
            raise RuntimeError(
                "Dynamic boundary state has leaves in both active and probationary: "
                + ", ".join(sorted(str(item) for item in overlap)[:8])
            )

    def _save(self) -> None:
        if not self.enabled:
            return
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(self.state, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.path)

    def migrate_permissions_to_fixed_schema(
        self,
        schema: dict[str, AtomicLeaf],
        current: dict[str, AtomicLeaf],
    ) -> None:
        """Map legacy post-start leaf permissions onto their create atom.

        Older runs rebuilt the inventory each iteration, so a resumed state may
        contain concrete IDs that are intentionally absent from the new fixed
        schema. Preserve their write permission without preserving the moving
        coordinate: active/probationary created leaves become permission on the
        stable component creation atom.
        """
        if not self.enabled or not self.state.get("initialized"):
            return

        def mapped_ids(values: Iterable[str]) -> tuple[set[str], list[dict[str, str]]]:
            result: set[str] = set()
            mappings: list[dict[str, str]] = []
            for raw_leaf_id in values:
                leaf_id = str(raw_leaf_id)
                if leaf_id in schema:
                    result.add(leaf_id)
                    continue
                observed = current.get(leaf_id)
                if observed is None:
                    continue
                owner = creation_leaf_id(observed.component)
                if owner in schema:
                    result.add(owner)
                    mappings.append({"from": leaf_id, "to": owner})
            return result, mappings

        active, active_mappings = mapped_ids(
            self.state.get("active_leaf_ids", [])
        )
        probationary, probationary_mappings = mapped_ids(
            self.state.get("probationary_leaf_ids", [])
        )
        probationary -= active
        mappings = active_mappings + probationary_mappings
        if not mappings:
            return
        self.state["active_leaf_ids"] = sorted(active)
        self.state["probationary_leaf_ids"] = sorted(probationary)
        self.state.setdefault("history", []).append(
            {
                "event": "fixed_schema_permission_migration",
                "mappings": mappings,
                "active_leaf_ids": sorted(active),
                "probationary_leaf_ids": sorted(probationary),
            }
        )
        self._save()

    def _seed_leaf_ids(self, leaves: dict[str, AtomicLeaf]) -> set[str]:
        evolvable = sorted(
            leaf_id
            for leaf_id, leaf in leaves.items()
            if leaf.mutability == LeafMutability.EVOLVABLE
        )
        if self.policy.seed_fraction is not None:
            sample_size = math.ceil(len(evolvable) * self.policy.seed_fraction)
            ranked = sorted(
                evolvable,
                key=lambda leaf_id: hashlib.sha256(
                    f"{self.policy.seed_random_seed}:{leaf_id}".encode("utf-8")
                ).hexdigest(),
            )
            return set(ranked[:sample_size])

        selected: set[str] = set()
        memory_policy_ids = {
            "short_term_memory.write_policy",
            "short_term_memory.recall_policy",
        }
        long_term_memory_ids = {
            leaf_id
            for leaf_id, leaf in leaves.items()
            if leaf.component == ComponentKind.LONG_TERM_MEMORY
            and leaf.mutability == LeafMutability.EVOLVABLE
        }
        # Explicit sections are the intended condensation surface. Fall back
        # to automatic leaves for Harnesses that have not added markers yet.
        explicit_long_term_memory_ids = {
            leaf_id
            for leaf_id in long_term_memory_ids
            if leaves[leaf_id].locator.kind == "explicit_marker"
        }
        seeded_long_term_memory_ids = (
            explicit_long_term_memory_ids or long_term_memory_ids
        )
        for leaf_id, leaf in leaves.items():
            if leaf.mutability != LeafMutability.EVOLVABLE:
                continue
            if (
                self.policy.include_long_term_memory
                and leaf_id in seeded_long_term_memory_ids
            ):
                selected.add(leaf_id)
            if self.policy.include_memory_policies and leaf_id in memory_policy_ids:
                selected.add(leaf_id)
            if (
                self.policy.include_conservative_tool_guidance
                and leaf.component == ComponentKind.TOOL_DESCRIPTIONS
                and leaf.locator.kind == "explicit_marker"
                and leaf_id.startswith("tool.")
                # The seed is a low-risk starting surface. Top-level tool
                # descriptions shape when/how a tool is used; parameter-level
                # guidance remains frozen until repeated evidence expands B_t.
                and leaf_id.endswith(".description")
            ):
                selected.add(leaf_id)
            if leaf_id in self.policy.seed_leaf_ids or any(
                fnmatch.fnmatchcase(leaf_id, pattern)
                for pattern in self.policy.seed_patterns
            ):
                selected.add(leaf_id)
        return selected

    def _replayed_initial_leaf_ids(
        self, leaves: dict[str, AtomicLeaf]
    ) -> tuple[set[str], dict[str, Any]]:
        raw_path = self.policy.initial_boundary_replay_artifact
        if not raw_path:
            raise RuntimeError("Replay mode has no selected-boundary artifact")
        artifact_path = Path(raw_path).expanduser().resolve()
        try:
            payload = json.loads(artifact_path.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Selected-boundary replay artifact is unreadable: {artifact_path}: {exc}"
            ) from exc
        selection = payload.get("selection", {}) or {}
        criteria = selection.get("criteria", {}) or {}
        coverage = payload.get("coverage", {}) or {}
        if criteria.get("probe_harness_retained") is not False:
            raise RuntimeError(
                "Replay artifact does not prove that selection probe harnesses "
                "were discarded"
            )
        selection_strategy = str(
            criteria.get("selection_strategy", "leaf_probe")
        ).strip().lower()
        if selection_strategy == "free_diff_attribution":
            validate_free_selection_artifact(payload)
        elif coverage.get("untested_leaf_ids"):
            raise RuntimeError(
                "Replay artifact has untested atomic leaves and is not a valid B0"
            )
        selected = {
            str(item)
            for item in selection.get("qualified_leaf_ids", []) or []
        }
        evolvable = {
            leaf_id
            for leaf_id, leaf in leaves.items()
            if leaf.mutability == LeafMutability.EVOLVABLE
        }
        unknown = selected - evolvable
        if unknown:
            raise RuntimeError(
                "Replay artifact selected an incompatible B0: "
                + ", ".join(sorted(unknown))
            )
        permanent = {
            str(item)
            for item in selection.get("permanently_locked_leaf_ids", []) or []
        }
        unknown_permanent = permanent - evolvable
        if unknown_permanent:
            raise RuntimeError(
                "Replay artifact permanently locks unknown atomic leaves: "
                + ", ".join(sorted(unknown_permanent))
            )
        digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
        return selected, {
            "mode": "selected_boundary_replay",
            "uncovered_leaf_ids": sorted(coverage.get("untouched_leaf_ids", [])),
            "uncovered_leaf_policy": criteria.get("uncovered_leaf_policy"),
            "artifact_path": str(artifact_path),
            "artifact_sha256": digest,
            "sampled_size": len(selected),
            "permanently_locked_leaf_ids": sorted(permanent),
        }

    def _ordered_exploration_ids(self, leaf_ids: Iterable[str]) -> list[str]:
        """Return the preregistered, model-independent coverage order."""
        return sorted(
            set(leaf_ids),
            key=lambda leaf_id: (
                hashlib.sha256(
                    f"{self.policy.seed_random_seed}:{leaf_id}".encode("utf-8")
                ).hexdigest(),
                leaf_id,
            ),
        )

    def _probe_units(self, leaves: dict[str, AtomicLeaf]) -> tuple[ProbeUnit, ...]:
        units = build_probe_units(leaves, seed=self.policy.seed_random_seed)
        selected = set(self.policy.selection_probe_unit_ids)
        if not selected:
            return units
        by_id = {unit.unit_id: unit for unit in units}
        unknown = selected - set(by_id)
        if unknown:
            raise RuntimeError(
                "Selected initial-boundary worker requested unknown probe units: "
                + ", ".join(sorted(unknown))
            )
        return tuple(unit for unit in units if unit.unit_id in selected)

    def _next_probe_unit(
        self, leaves: dict[str, AtomicLeaf]
    ) -> ProbeUnit | None:
        tested = set(self.state.get("exploration_tested_probe_unit_ids", []))
        permanently_locked = set(
            self.state.get("permanently_locked_leaf_ids", [])
        )
        for unit in self._probe_units(leaves):
            if unit.unit_id in tested:
                continue
            if set(unit.member_leaf_ids) <= permanently_locked:
                continue
            return unit
        return None

    def _activate_probe_unit(self, unit: ProbeUnit) -> None:
        members = list(unit.member_leaf_ids)
        self.state["active_probe_unit_id"] = unit.unit_id
        self.state["active_probe_primary_leaf_id"] = unit.primary_leaf_id
        self.state["active_probe_unit_leaf_ids"] = members
        self.state["active_leaf_ids"] = members
        self.state["probationary_leaf_ids"] = []
        exposed_units = set(
            self.state.get("exploration_exposed_probe_unit_ids", [])
        )
        exposed_units.add(unit.unit_id)
        self.state["exploration_exposed_probe_unit_ids"] = sorted(exposed_units)
        exposed = set(self.state.get("exploration_exposed_leaf_ids", []))
        exposed.update(members)
        self.state["exploration_exposed_leaf_ids"] = sorted(exposed)

    def _exploration_frontier(
        self,
        candidate_ids: Iterable[str],
    ) -> list[str]:
        """Prioritize leaves without an actual candidate outcome.

        Merely exposing a leaf in B_t does not show that the model explored it:
        the leaf may have been ignored. A leaf leaves this frontier only after
        candidate outcome processing records a real attempt.
        """
        ordered = self._ordered_exploration_ids(candidate_ids)
        if not self.selecting_initial_boundary:
            return ordered
        tested = set(self.state.get("exploration_tested_leaf_ids", []))
        untested = [leaf_id for leaf_id in ordered if leaf_id not in tested]
        if not untested:
            return ordered
        return untested[: self.policy.exploration_frontier_size]

    def initialize_or_reconcile(
        self,
        leaves: dict[str, AtomicLeaf],
        *,
        iteration: int,
    ) -> None:
        if not self.enabled:
            return
        evolvable = {
            leaf_id
            for leaf_id, leaf in leaves.items()
            if leaf.mutability == LeafMutability.EVOLVABLE
        }
        if not self.state.get("initialized"):
            if self.policy.initial_boundary_mode == "selected":
                first_unit = self._next_probe_unit(leaves)
                if first_unit is None:
                    raise RuntimeError(
                        "Selected initial-boundary discovery has no evolvable probe units"
                    )
                seed = set(first_unit.member_leaf_ids)
                replay_initialization = None
            elif self.policy.initial_boundary_mode == "replay":
                seed, replay_initialization = self._replayed_initial_leaf_ids(leaves)
                primary_seed = set(seed)
                # Bounded discovery cannot grant write permission to an atom
                # without evidence merely through a creation dependency.
                if replay_initialization.get("uncovered_leaf_policy") != "frozen":
                    seed = dependency_closed_leaf_ids(seed, leaves)
                replay_initialization["primary_leaf_ids"] = sorted(primary_seed)
                replay_initialization["effective_leaf_ids"] = sorted(seed)
                replay_initialization["sampled_size"] = len(seed)
                self.state["permanently_locked_leaf_ids"] = list(
                    replay_initialization.get("permanently_locked_leaf_ids", [])
                )
            elif self.policy.initial_boundary_mode == "manual":
                seed = set(self.policy.seed_leaf_ids)
                if not seed or not seed <= evolvable:
                    raise ValueError(
                        "manual initial boundary requires explicit evolvable leaf IDs; "
                        f"invalid IDs: {sorted(seed - evolvable)}"
                    )
                if self.policy.seed_fraction is not None or self.policy.seed_patterns:
                    raise ValueError("manual initial boundary cannot use fractions or patterns")
                primary_seed = set(seed)
                if dependency_closed_leaf_ids(seed, leaves) != seed:
                    raise ValueError("manual initial boundary must include required dependencies")
                replay_initialization = None
            else:
                seed = self._seed_leaf_ids(leaves)
                primary_seed = set(seed)
                seed = dependency_closed_leaf_ids(seed, leaves)
                replay_initialization = None
            self.state["initialized"] = True
            self.state["seed_profile_version"] = self.seed_profile_version
            self.state["active_leaf_ids"] = sorted(seed)
            self.state["probationary_leaf_ids"] = []
            if self.policy.initial_boundary_mode == "selected":
                self._activate_probe_unit(first_unit)
                mode = "selected_probe_frontier"
                initialization = {
                    "mode": mode,
                    "universe_size": len(evolvable),
                    "probe_unit_count": len(self._probe_units(leaves)),
                    "primary_leaf_id": first_unit.primary_leaf_id,
                    "probe_unit_id": first_unit.unit_id,
                    "effective_leaf_ids": list(first_unit.member_leaf_ids),
                    "frontier_size": self.policy.exploration_frontier_size,
                    "random_seed": self.policy.seed_random_seed,
                    "sampling_method": "sha256_ordered_exhaustive_probe",
                }
            elif self.policy.initial_boundary_mode == "replay":
                assert replay_initialization is not None
                mode = "selected_boundary_replay"
                initialization = replay_initialization
            elif self.policy.initial_boundary_mode == "manual":
                mode = "manual_explicit"
                initialization = {
                    "mode": mode,
                    "universe_size": len(evolvable),
                    "primary_leaf_ids": sorted(primary_seed),
                    "effective_leaf_ids": sorted(seed),
                    "selection_evidence_claimed": False,
                }
            elif self.policy.seed_fraction is not None:
                mode = "seeded_random_fraction"
                initialization = {
                    "mode": mode,
                    "requested_fraction": self.policy.seed_fraction,
                    "universe_size": len(evolvable),
                    "sampled_size": len(seed),
                    "random_seed": self.policy.seed_random_seed,
                    "sampling_method": "sha256_rank_without_replacement_ceil",
                    "primary_leaf_ids": sorted(primary_seed),
                    "effective_leaf_ids": sorted(seed),
                }
            else:
                mode = "legacy_configured" if seed else "empty"
                initialization = {
                    "mode": mode,
                    "primary_leaf_ids": sorted(primary_seed),
                    "effective_leaf_ids": sorted(seed),
                }
            self.state["seed_initialization"] = initialization
            if self.policy.initial_boundary_mode != "selected":
                self.state["selected_initial_leaf_ids"] = sorted(seed)
            if self.policy.initial_boundary_mode == "selected":
                self.state["exploration_exposed_leaf_ids"] = sorted(seed)
            elif self.policy.post_selection_boundary_mode == "fixed":
                self.state["locked_leaf_ids"] = sorted(seed)
            self.state["history"].append(
                {
                    "iteration": iteration,
                    "event": "seed_initialized",
                    "leaf_ids": sorted(seed),
                    "mode": mode,
                }
            )
        else:
            self.state["active_leaf_ids"] = sorted(
                set(self.state.get("active_leaf_ids", [])) & evolvable
            )
            self.state["probationary_leaf_ids"] = sorted(
                set(self.state.get("probationary_leaf_ids", [])) & evolvable
            )
            self._migrate_seed_profile(leaves)
        permanently_locked = (
            set(self.state.get("permanently_locked_leaf_ids", [])) & evolvable
        )
        self.state["permanently_locked_leaf_ids"] = sorted(permanently_locked)
        self.state["active_leaf_ids"] = sorted(
            set(self.state.get("active_leaf_ids", [])) - permanently_locked
        )
        self.state["probationary_leaf_ids"] = sorted(
            set(self.state.get("probationary_leaf_ids", [])) - permanently_locked
        )
        if self.boundary_is_frozen:
            locked = sorted(
                (set(self.state.get("locked_leaf_ids", [])) & evolvable)
                - permanently_locked
            )
            if not locked:
                raise RuntimeError(
                    "Two-stage boundary is frozen but no locked leaf remains in "
                    "the fixed atomic universe"
                )
            self.state["locked_leaf_ids"] = locked
            self.state["active_leaf_ids"] = locked
            self.state["probationary_leaf_ids"] = []
        self.state["selected_initial_leaf_ids"] = sorted(
            set(self.state.get("selected_initial_leaf_ids", [])) & evolvable
        )
        if self.policy.initial_boundary_mode == "selected":
            self.state["exploration_exposed_leaf_ids"] = sorted(
                set(self.state.get("exploration_exposed_leaf_ids", [])) & evolvable
            )
            self.state["exploration_tested_leaf_ids"] = sorted(
                set(self.state.get("exploration_tested_leaf_ids", [])) & evolvable
            )
            self.state["permanently_locked_leaf_ids"] = sorted(
                set(self.state.get("permanently_locked_leaf_ids", [])) & evolvable
            )
            self.state["active_probe_unit_leaf_ids"] = sorted(
                set(self.state.get("active_probe_unit_leaf_ids", [])) & evolvable
            )
        evidence = self.state.setdefault("evidence", {})
        for leaf_id in evolvable:
            item = evidence.setdefault(leaf_id, _empty_evidence())
            for key, value in _empty_evidence().items():
                item.setdefault(key, value)
            self._refresh_effective_score(item)
        for leaf_id in list(evidence):
            if leaf_id not in evolvable:
                del evidence[leaf_id]
        self._repair_legacy_invalid_candidate_evidence()
        self.state["last_seen_universe"] = sorted(evolvable)
        self._save()

    def initialize_from_probation_baseline(
        self,
        leaves: dict[str, AtomicLeaf],
        *,
        iteration: int,
        score: float,
        total_score: float,
    ) -> set[str]:
        """Return the model-independent initial boundary.

        ``score`` and ``total_score`` remain in the signature for resume
        compatibility, but deliberately do not influence ``B_0``. A configured
        random fraction is sampled only from the stable evolvable leaf universe.
        """
        del score, total_score
        self.initialize_or_reconcile(leaves, iteration=iteration)
        return self.editable_leaf_ids

    def _migrate_seed_profile(self, leaves: dict[str, AtomicLeaf]) -> None:
        """Prune unused parameter guidance admitted by the legacy seed.

        Version 1 seeded every explicit tool guidance fragment. Version 2 keeps
        only top-level tool descriptions. A leaf with actual candidate evidence
        is preserved because it may have been admitted by the boundary algorithm
        rather than merely inherited from the old seed.
        """
        if int(self.state.get("seed_profile_version", 1)) >= self.seed_profile_version:
            return
        active = set(self.state.get("active_leaf_ids", []))
        explicitly_configured = set(self.policy.seed_leaf_ids)
        legacy_suffixes = (
            ".action_guidance",
            ".category_guidance",
            ".key_guidance",
            ".value_guidance",
            ".query_guidance",
        )
        candidate_leaf_ids = {
            str(leaf_id)
            for raw_ids in self.state.get("candidate_leaves", {}).values()
            for leaf_id in (raw_ids or [])
        }
        removed: list[str] = []
        for leaf_id in sorted(active):
            leaf = leaves.get(leaf_id)
            if (
                leaf is None
                or leaf.component != ComponentKind.TOOL_DESCRIPTIONS
                or not leaf_id.endswith(legacy_suffixes)
                or leaf_id in explicitly_configured
                or any(
                    fnmatch.fnmatchcase(leaf_id, pattern)
                    for pattern in self.policy.seed_patterns
                )
            ):
                continue
            evidence = self.state.get("evidence", {}).get(leaf_id, {}) or {}
            has_evidence = bool(
                int(evidence.get("last_touched_batch", 0))
                or int(evidence.get("last_effective_batch", 0))
                or int(evidence.get("successful_uses", 0))
                or int(evidence.get("failed_uses", 0))
                or int(evidence.get("crash_count", 0))
                or leaf_id in candidate_leaf_ids
            )
            if has_evidence:
                continue
            active.remove(leaf_id)
            removed.append(leaf_id)
        self.state["active_leaf_ids"] = sorted(active)
        remaining_editable = active | set(
            self.state.get("probationary_leaf_ids", [])
        )
        self.state["seed_profile_version"] = self.seed_profile_version
        self.state["history"].append(
            {
                "event": "seed_profile_migrated",
                "from_version": 1,
                "to_version": self.seed_profile_version,
                "removed_unused_leaf_ids": removed,
            }
        )

    def _repair_legacy_invalid_candidate_evidence(self) -> None:
        """Remove pre-v1 evidence created by forbidden collateral edits.

        Older runs registered every semantic leaf in a quarantined invalid
        candidate. That made frozen YAML leaves look selected and failed even
        though B_t never admitted them. The candidate-id convention lets us
        repair those persisted runs once without rewriting valid history.
        """
        if int(self.state.get("admission_evidence_version", 0)) >= 1:
            return
        admitted = self.global_editable_leaf_ids
        evidence = self.state.setdefault("evidence", {})
        processed = self.state.get("processed_candidate_outcomes", {})
        candidate_leaves = self.state.setdefault("candidate_leaves", {})
        for candidate_id, raw_leaf_ids in list(candidate_leaves.items()):
            if "-invalid-" not in candidate_id:
                continue
            original = set(raw_leaf_ids)
            retained = original & admitted
            removed = original - retained
            candidate_leaves[candidate_id] = sorted(retained)
            outcome = processed.get(candidate_id)
            counter = (
                "successful_uses" if outcome == "success" else "failed_uses"
                if outcome == "failure"
                else None
            )
            if counter is None:
                continue
            for leaf_id in removed:
                item = evidence.setdefault(leaf_id, _empty_evidence())
                item[counter] = max(0, int(item.get(counter, 0)) - 1)
                invalid_reward = 2 if outcome == "success" else -1
                item["validated_outcome_score"] = int(
                    item.get("validated_outcome_score", 0)
                ) - invalid_reward
                self._refresh_effective_score(item)
                if int(item.get("last_touched_batch", 0)) == int(
                    self.state.get("stream_batches_seen", 0)
                ):
                    item["last_touched_batch"] = 0
        self.state["admission_evidence_version"] = 1

    def snapshot(
        self,
        input_dir: Path,
        leaves: dict[str, AtomicLeaf],
        *,
        iteration: int,
    ) -> Path | None:
        if not self.enabled:
            return None
        self.initialize_or_reconcile(leaves, iteration=iteration)
        path = self.refresh_public_snapshot(input_dir, leaves, iteration=iteration)
        # Keep the full controller state separately so --start-iteration can
        # restore the exact evidence counters and boundary, not only the public
        # read-only view shown to Evolve.
        state_snapshot = input_dir / "modification_boundary_state.json"
        state_snapshot.write_text(
            json.dumps(self.state, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return path

    def refresh_public_snapshot(
        self,
        input_dir: Path,
        leaves: dict[str, AtomicLeaf],
        *,
        iteration: int,
    ) -> Path:
        """Refresh the agent-facing view without changing the resume snapshot."""
        evolvable = {
            leaf_id
            for leaf_id, leaf in leaves.items()
            if leaf.mutability == LeafMutability.EVOLVABLE
        }
        global_active = set(self.state.get("active_leaf_ids", []))
        global_probationary = set(self.state.get("probationary_leaf_ids", []))
        permanently_locked = set(
            self.state.get("permanently_locked_leaf_ids", [])
        )
        editable = self.editable_leaf_ids
        active = global_active & editable
        probationary = global_probationary & editable
        raw_transition = self.state.get("phase_transition")
        public_transition = None
        if isinstance(raw_transition, dict):
            public_transition = {
                key: raw_transition[key]
                for key in (
                    "iteration",
                    "stream_batch",
                    "from_phase",
                    "to_phase",
                    "post_selection_boundary_mode",
                )
                if key in raw_transition
            }
        public_policy = asdict(self.policy)
        for identity_field in (
            "seed_leaf_ids",
            "seed_patterns",
            "initial_boundary_replay_artifact",
        ):
            public_policy.pop(identity_field, None)
        payload = {
            "schema_version": self.schema_version,
            "iteration": iteration,
            "phase": self.phase,
            "boundary_frozen": self.boundary_is_frozen,
            "locked_leaf_ids": sorted(
                set(self.state.get("locked_leaf_ids", [])) - permanently_locked
            ),
            "selected_initial_leaf_ids": sorted(
                set(self.state.get("selected_initial_leaf_ids", []))
                - permanently_locked
            ),
            "phase_transition": public_transition,
            "post_selection_boundary_mode": (
                self.policy.post_selection_boundary_mode
            ),
            "exploration_exposed_leaf_ids": sorted(
                set(self.state.get("exploration_exposed_leaf_ids", []))
                - permanently_locked
            ),
            "exploration_tested_leaf_ids": sorted(
                set(self.state.get("exploration_tested_leaf_ids", []))
                - permanently_locked
            ),
            "selection_outcomes": {
                leaf_id: outcome
                for leaf_id, outcome in self.state.get(
                    "selection_outcomes", {}
                ).items()
                if leaf_id not in permanently_locked
            },
            # Permanent-lock identities remain in durable controller artifacts
            # for audit, but are intentionally withheld from both evolution
            # and boundary-review prompts so the agent cannot propose them.
            "permanently_locked_count": len(
                set(self.state.get("permanently_locked_leaf_ids", []))
            ),
            "active_leaf_ids": sorted(active),
            "probationary_leaf_ids": sorted(probationary),
            "editable_leaf_ids": sorted(active | probationary),
            "frozen_leaf_ids": sorted(
                evolvable - active - probationary - permanently_locked
            ),
            "global_active_leaf_ids": sorted(global_active),
            "global_probationary_leaf_ids": sorted(global_probationary),
            "episodic_state_leaf_ids": sorted(
                leaf_id
                for leaf_id, leaf in leaves.items()
                if leaf.mutability == LeafMutability.EPISODIC_STATE
            ),
            "stream_batches_seen": self.state.get("stream_batches_seen", 0),
            "formal_stream_batches_seen": self.state.get(
                "formal_stream_batches_seen", 0
            ),
            "boundary_updates": self.state.get("boundary_updates", 0),
            "policy": public_policy,
        }
        path = input_dir / "modification_boundary.json"
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return path

    def violation_reason(self, leaf_changes: Iterable[LeafChange]) -> str | None:
        """Return a fail-closed reason when a candidate writes outside B_t."""
        if not self.enabled:
            return None
        leaf_changes = list(leaf_changes)
        deleted_fixed = sorted(
            change.leaf_id
            for change in leaf_changes
            if change.kind == LeafChangeKind.DELETED
            and not is_creation_leaf_id(change.leaf_id)
        )
        if deleted_fixed:
            return (
                "Fixed atomic schema violation: existing leaf identities may not "
                "be deleted or renamed during an experiment: "
                + ", ".join(deleted_fixed[:8])
            )
        editable = self.editable_leaf_ids
        forbidden = sorted(
            {
                change.leaf_id
                for change in leaf_changes
                if change.leaf_id not in editable
            }
        )
        if forbidden:
            preview = ", ".join(forbidden[:8])
            suffix = "" if len(forbidden) <= 8 else f" (+{len(forbidden) - 8} more)"
            return (
                f"Dynamic modification-boundary violation: {len(forbidden)} changed "
                f"leaves are outside active/probationary B_t: {preview}{suffix}"
            )
        if self.selecting_initial_boundary and leaf_changes:
            frontier = set(self._exploration_frontier(editable))
            changed = {change.leaf_id for change in leaf_changes}
            if frontier and not changed & frontier:
                return (
                    "Two-stage exploration violation: candidate did not test any "
                    "leaf in the required frontier: "
                    + ", ".join(sorted(frontier))
                )
        return None

    def selection_probe_incomplete_reason(
        self, leaf_changes: Iterable[LeafChange]
    ) -> str | None:
        """Require every compound creation probe to exercise its full unit."""
        if not self.selecting_initial_boundary:
            return None
        required = set(self.state.get("active_probe_unit_leaf_ids", []))
        if len(required) <= 1:
            return None
        changed = {change.leaf_id for change in leaf_changes}
        missing = sorted(required - changed)
        if not missing:
            return None
        return (
            "Incomplete dependency-closed creation probe unit: candidate must "
            "change every required creation and registration atom together; missing "
            + ", ".join(missing)
        )

    def workspace_violation_reason(
        self,
        before_root: Path,
        after_root: Path,
        leaf_changes: Iterable[LeafChange],
        schema_leaves: dict[str, AtomicLeaf] | None = None,
    ) -> str | None:
        """Enforce B_t both semantically and at source-range granularity.

        Leaf hashes alone cannot see an edit to Markdown headings or marker
        comments when another allowed leaf in the same file also changes.  The
        line guard prevents such an unindexed edit from riding along with an
        admitted leaf change.
        """
        semantic_reason = self.violation_reason(leaf_changes)
        if semantic_reason or not self.enabled:
            return semantic_reason
        schema_leaves = schema_leaves or {}
        schema_ids = set(schema_leaves)
        fixed_paths = {
            leaf.locator.path
            for leaf_id, leaf in schema_leaves.items()
            if not is_creation_leaf_id(leaf_id) and leaf.locator.path
        }
        before_index = self._index_for_guard(before_root)
        after_index = self._index_for_guard(after_root)

        def source_is_editable(leaf_id: str, leaf: AtomicLeaf) -> bool:
            if leaf_id in self.editable_leaf_ids:
                return True
            return (
                leaf_id not in schema_ids
                and creation_leaf_id(leaf.component) in self.editable_leaf_ids
            )

        def path_is_creation_owned(relative: str) -> bool:
            component = classify_component(relative)
            return bool(
                component is not None
                and relative not in fixed_paths
                and creation_leaf_id(component) in self.editable_leaf_ids
            )

        before_leaves = {
            leaf_id: leaf
            for leaf_id, leaf in before_index.items()
            if source_is_editable(leaf_id, leaf)
        }
        after_leaves = {
            leaf_id: leaf
            for leaf_id, leaf in after_index.items()
            if source_is_editable(leaf_id, leaf)
        }
        raw_changes = changed_paths(
            snapshot_workspace(before_root), snapshot_workspace(after_root)
        )
        violations: list[str] = []
        for relative in sorted(raw_changes):
            before_path = before_root / relative
            after_path = after_root / relative
            if not before_path.exists() or not after_path.exists():
                if path_is_creation_owned(relative):
                    continue
                violations.append(f"{relative} (file creation/deletion)")
                continue
            if path_is_creation_owned(relative):
                continue
            try:
                before_lines = before_path.read_text(encoding="utf-8").splitlines(
                    keepends=True
                )
                after_lines = after_path.read_text(encoding="utf-8").splitlines(
                    keepends=True
                )
            except (OSError, UnicodeDecodeError):
                violations.append(f"{relative} (non-text/unreadable change)")
                continue
            before_ranges = self._allowed_ranges(before_leaves.values(), relative)
            after_ranges = self._allowed_ranges(after_leaves.values(), relative)
            matcher = difflib.SequenceMatcher(
                a=before_lines, b=after_lines, autojunk=False
            )
            for tag, old_start, old_end, new_start, new_end in matcher.get_opcodes():
                if tag == "equal":
                    continue
                old_changed = range(old_start + 1, old_end + 1)
                new_changed = range(new_start + 1, new_end + 1)
                if not self._lines_covered_or_blank(
                    old_changed, before_ranges, before_lines
                ) or not self._lines_covered_or_blank(
                    new_changed, after_ranges, after_lines
                ):
                    old_label = (
                        f"{old_start + 1}-{old_end}" if old_end > old_start else "insert"
                    )
                    new_label = (
                        f"{new_start + 1}-{new_end}" if new_end > new_start else "delete"
                    )
                    violations.append(
                        f"{relative} (old {old_label}, new {new_label})"
                    )
                    break
        if not violations:
            return None
        preview = ", ".join(violations[:6])
        suffix = "" if len(violations) <= 6 else f" (+{len(violations) - 6} more)"
        return (
            "Dynamic modification-boundary source-range violation: changed "
            f"content is not fully covered by editable leaves: {preview}{suffix}"
        )

    @staticmethod
    def _index_for_guard(root: Path) -> dict[str, AtomicLeaf]:
        # Local import avoids making leaf indexing a constructor-time cost.
        from .leaves import index_workspace

        return index_workspace(root)

    @staticmethod
    def _allowed_ranges(
        leaves: Iterable[AtomicLeaf], relative_path: str
    ) -> list[tuple[int, int]]:
        ranges: list[tuple[int, int]] = []
        for leaf in leaves:
            if leaf.locator.path != relative_path:
                continue
            start = leaf.locator.start_line
            end = leaf.locator.end_line
            if start is None or end is None:
                return [(1, 2**31 - 1)]
            if leaf.locator.kind == "explicit_marker":
                # Marker delimiters define leaf identity and must stay frozen.
                # Only the body between them belongs to the editable leaf.
                start += 1
                end -= 1
                if start > end:
                    continue
            ranges.append((start, end))
        return ranges

    @staticmethod
    def _lines_covered(
        lines: Iterable[int], ranges: Iterable[tuple[int, int]]
    ) -> bool:
        ranges = tuple(ranges)
        return all(any(start <= line <= end for start, end in ranges) for line in lines)

    @staticmethod
    def _lines_covered_or_blank(
        lines: Iterable[int],
        ranges: Iterable[tuple[int, int]],
        source_lines: list[str],
    ) -> bool:
        """Permit separator whitespace around otherwise-owned source ranges."""
        ranges = tuple(ranges)
        return all(
            any(start <= line <= end for start, end in ranges)
            or not source_lines[line - 1].strip()
            for line in lines
        )

    def query_context(self, leaves: dict[str, AtomicLeaf]) -> dict[str, Any] | None:
        if not self.enabled:
            return None

        def describe(leaf_id: str) -> dict[str, Any]:
            leaf = leaves[leaf_id]
            raw_evidence = self.state.get("evidence", {}).get(leaf_id, {})
            return {
                "leaf_id": leaf_id,
                "component": leaf.component.value,
                "path": leaf.locator.path,
                "locator_kind": leaf.locator.kind,
                "selector": leaf.locator.selector,
                "preview": leaf.content_preview,
                "candidate_outcomes": {
                    "successful": int(raw_evidence.get("successful_uses", 0)),
                    "failed": int(raw_evidence.get("failed_uses", 0)),
                    "crashes": int(raw_evidence.get("crash_count", 0)),
                },
                "boundary_priority_score": int(raw_evidence.get("score", 0)),
                "validated_outcome_score": int(
                    raw_evidence.get("validated_outcome_score", 0)
                ),
                "contraction_evidence": self._contraction_evidence(raw_evidence),
                "inactivity_penalty": int(
                    raw_evidence.get("inactivity_penalty", 0)
                ),
                "last_touched_batch": int(
                    raw_evidence.get("last_touched_batch", 0)
                ),
                "last_effective_batch": int(
                    raw_evidence.get("last_effective_batch", 0)
                ),
                "inactivity_updates": int(
                    raw_evidence.get("inactivity_updates", 0)
                ),
            }

        effective_ids = self.editable_leaf_ids
        global_ids = self.global_editable_leaf_ids
        active = [
            describe(leaf_id)
            for leaf_id in self.state.get("active_leaf_ids", [])
            if leaf_id in leaves and leaf_id in effective_ids
        ]
        probationary = [
            describe(leaf_id)
            for leaf_id in self.state.get("probationary_leaf_ids", [])
            if leaf_id in leaves and leaf_id in effective_ids
        ]
        update_no = int(self.state.get("boundary_updates", 0))
        all_frozen_ids = [
            leaf_id
            for leaf_id, leaf in sorted(leaves.items())
            if leaf.mutability == LeafMutability.EVOLVABLE
            and leaf_id not in effective_ids
        ]
        permanently_locked = set(
            self.state.get("permanently_locked_leaf_ids", [])
        )
        admissible_frozen_ids = (
            []
            if self.boundary_is_frozen
            else [
                leaf_id
                for leaf_id in all_frozen_ids
                if leaf_id not in permanently_locked
                if update_no
                >= int(
                    (self.state.get("evidence", {}).get(leaf_id, {}) or {}).get(
                        "cooldown_until_update", 0
                    )
                )
            ]
        )
        exploration_frontier_ids: list[str] = []
        expansion_frontier_ids: list[str] = []
        if self.selecting_initial_boundary:
            # The evolution frontier focuses the writable leaves that still
            # need a candidate outcome. The expansion frontier separately
            # rotates untested frozen leaves into B_t.
            exploration_frontier_ids = self._exploration_frontier(
                effective_ids
            )
            expansion_frontier_ids = self._exploration_frontier(
                admissible_frozen_ids
            )
        eligible_frozen_ids = (
            expansion_frontier_ids
            if expansion_frontier_ids
            else admissible_frozen_ids
        )
        cooldown_frozen_ids = sorted(
            set(all_frozen_ids)
            - set(admissible_frozen_ids)
            - permanently_locked
        )
        queued_frozen_ids = sorted(
            set(admissible_frozen_ids) - set(eligible_frozen_ids)
        )
        frozen = [describe(leaf_id) for leaf_id in eligible_frozen_ids]
        evolvable_count = sum(
            leaf.mutability == LeafMutability.EVOLVABLE for leaf in leaves.values()
        )
        stream_batches_seen = int(self.state.get("stream_batches_seen", 0))
        exposed_count = len(
            set(self.state.get("exploration_exposed_leaf_ids", []))
            & {
                leaf_id
                for leaf_id, leaf in leaves.items()
                if leaf.mutability == LeafMutability.EVOLVABLE
            }
        )
        tested_count = len(
            set(self.state.get("exploration_tested_leaf_ids", []))
            & {
                leaf_id
                for leaf_id, leaf in leaves.items()
                if leaf.mutability == LeafMutability.EVOLVABLE
            }
        )
        batches_since_update = stream_batches_seen - int(
            self.state.get("last_update_stream_batch", 0)
        )
        active_probe_unit = None
        if self.selecting_initial_boundary and self.state.get(
            "active_probe_unit_id"
        ):
            active_probe_unit = {
                "unit_id": self.state.get("active_probe_unit_id"),
                "primary_leaf_id": self.state.get(
                    "active_probe_primary_leaf_id"
                ),
                "member_leaf_ids": list(
                    self.state.get("active_probe_unit_leaf_ids", [])
                ),
                "require_all_members": len(
                    self.state.get("active_probe_unit_leaf_ids", [])
                )
                > 1,
            }
        return {
            "phase": self.phase,
            "boundary_frozen": self.boundary_is_frozen,
            "selection_probe_task_count": (
                self.policy.selection_probe_task_count
            ),
            "active_probe_unit": active_probe_unit,
            "locked_leaf_ids": sorted(
                set(self.state.get("locked_leaf_ids", [])) - permanently_locked
            ),
            "selected_initial_leaf_ids": sorted(
                set(self.state.get("selected_initial_leaf_ids", []))
                - permanently_locked
            ),
            "post_selection_boundary_mode": (
                self.policy.post_selection_boundary_mode
            ),
            "exploration_stream_batches": self.policy.exploration_stream_batches,
            "exploration_max_stream_batches": (
                self.policy.exploration_max_stream_batches
            ),
            "exploration_target_fraction": self.policy.exploration_target_fraction,
            "exploration_frontier_leaf_ids": exploration_frontier_ids,
            "exploration_expansion_frontier_leaf_ids": expansion_frontier_ids,
            "exploration_coverage": {
                "universe_count": evolvable_count,
                "exposed_count": exposed_count,
                "tested_count": tested_count,
                "exposed_fraction": (
                    exposed_count / evolvable_count if evolvable_count else 0.0
                ),
                "tested_fraction": (
                    tested_count / evolvable_count if evolvable_count else 0.0
                ),
            },
            "selection_outcomes": {
                leaf_id: outcome
                for leaf_id, outcome in self.state.get(
                    "selection_outcomes", {}
                ).items()
                if leaf_id not in permanently_locked
            },
            "permanently_locked_count": len(permanently_locked),
            "exploration_batches_remaining": max(
                0,
                self.policy.exploration_stream_batches - stream_batches_seen,
            ),
            "active": active,
            "probationary": probationary,
            # Only leaves that can actually be admitted are exposed as review
            # targets. Cooldown identities are deliberately withheld so the
            # agent cannot spend its bounded choice on a guaranteed rejection.
            "frozen": frozen,
            "editable_count": len(active) + len(probationary),
            "globally_editable_count": len(global_ids),
            "frozen_count": len(all_frozen_ids),
            "eligible_frozen_count": len(eligible_frozen_ids),
            "ineligible_frozen_counts": {
                "cooldown": (
                    0 if self.boundary_is_frozen else len(cooldown_frozen_ids)
                ),
                "phase_locked": (
                    len(all_frozen_ids) if self.boundary_is_frozen else 0
                ),
                "exploration_queue": len(queued_frozen_ids),
                "permanent_lock": len(
                    set(all_frozen_ids) & permanently_locked
                ),
            },
            "globally_frozen_count": evolvable_count - len(global_ids),
            "stream_batches_seen": stream_batches_seen,
            "formal_stream_batches_seen": int(
                self.state.get("formal_stream_batches_seen", 0)
            ),
            "boundary_updates": int(self.state.get("boundary_updates", 0)),
            "next_boundary_update_in_stream_batches": max(
                0,
                self.policy.update_interval_stream_batches - batches_since_update,
            ),
            "max_expand_per_update": self.policy.max_expand_per_update,
            "max_contract_per_update": self.policy.max_contract_per_update,
            "contract_score_threshold": self.policy.contract_score_threshold,
            "contraction_window": self.policy.contraction_window,
            "contraction_min_failures": self.policy.contraction_min_failures,
            "max_probation_updates": self.policy.max_probation_updates,
            "update_interval_stream_batches": self.policy.update_interval_stream_batches,
        }

    @staticmethod
    def candidate_fingerprint(leaf_changes: Iterable[LeafChange]) -> str | None:
        payload = [
            {
                "leaf_id": change.leaf_id,
                "kind": change.kind.value,
                "after_hash": change.after_hash,
                "before_hash": change.before_hash,
            }
            for change in sorted(leaf_changes, key=lambda item: item.leaf_id)
        ]
        if not payload:
            return None
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def candidate_repetition_reason(self, fingerprint: str | None) -> str | None:
        if (
            not self.enabled
            or not self.policy.reject_duplicate_candidates
            or not fingerprint
        ):
            return None
        if self.state.get("fingerprint_outcomes", {}).get(fingerprint) != "failure":
            return None
        return "Duplicate candidate fingerprint was already rejected or rolled back"

    def register_candidate(
        self,
        candidate_id: str | None,
        leaf_ids: Iterable[str],
        status: Any,
        *,
        fingerprint: str | None = None,
        leaf_fingerprints: dict[str, str] | None = None,
    ) -> None:
        if not self.enabled or not candidate_id:
            return
        # A quarantined candidate may contain both one legal target and many
        # forbidden collateral edits. Only leaves that were actually admitted
        # to B_t are eligible for success/failure evidence. Otherwise a rejected
        # out-of-boundary write pollutes the frozen leaves' evidence counters.
        admitted_leaf_ids = set(leaf_ids) & self.global_editable_leaf_ids
        if self.selecting_initial_boundary and not admitted_leaf_ids:
            # A quarantined/no-op proposal still consumes its one-shot probe.
            # Associate it with the isolated active unit so selection advances
            # instead of retrying the same leaf indefinitely.
            admitted_leaf_ids = set(
                self.state.get("active_probe_unit_leaf_ids", [])
            )
        self.state.setdefault("candidate_leaves", {})[candidate_id] = sorted(
            admitted_leaf_ids
        )
        if fingerprint:
            self.state.setdefault("candidate_fingerprints", {})[
                candidate_id
            ] = fingerprint
        if leaf_fingerprints:
            self.state.setdefault("candidate_leaf_fingerprints", {})[candidate_id] = dict(leaf_fingerprints)
        self._apply_candidate_outcome(candidate_id, status)
        self._save()

    def sync_candidate_outcomes(self, candidates: dict[str, Any]) -> list[str]:
        if not self.enabled:
            return []
        changed = False
        events: list[str] = []
        for candidate_id, candidate in candidates.items():
            before = dict(self.state.get("processed_candidate_outcomes", {}))
            events.extend(self._apply_candidate_outcome(candidate_id, candidate))
            changed = changed or before != self.state.get(
                "processed_candidate_outcomes", {}
            )
        if changed:
            self._save()
        return events

    @staticmethod
    def _candidate_reward(candidate: Any) -> int:
        """Paired performance evidence is independent of code retention."""
        observations = getattr(candidate, "observations", ()) or ()
        if not observations:
            return 0
        delta = float(observations[-1].global_delta)
        return 1 if delta > 1e-9 else -1 if delta < -1e-9 else 0

    @staticmethod
    def _candidate_crashed(candidate: Any) -> bool:
        """Detect a candidate-caused Harness outage, not ordinary task failure."""
        observations = list(getattr(candidate, "observations", ()) or ())
        baseline_results = dict(
            getattr(candidate, "baseline_task_results", {}) or {}
        )
        if not observations or not baseline_results:
            return False
        latest = observations[-1]
        total = len(baseline_results)
        return (
            int(getattr(latest, "exception_count", 0)) >= total
            and int(getattr(candidate, "baseline_exception_count", 0)) < total
        )

    @staticmethod
    def _candidate_harness_load_failed(candidate: Any) -> bool:
        observations = list(getattr(candidate, "observations", ()) or ())
        return bool(
            observations
            and getattr(observations[-1], "harness_load_failure", False)
        )

    @staticmethod
    def _candidate_harness_load_failure_reason(candidate: Any) -> str | None:
        observations = list(getattr(candidate, "observations", ()) or ())
        if not observations:
            return None
        reason = getattr(
            observations[-1], "harness_load_failure_reason", None
        )
        return str(reason) if reason else None

    def _apply_selection_probe_outcome(
        self,
        *,
        candidate_id: str,
        candidate: Any,
        status_value: str,
    ) -> list[str]:
        """Record a paired probe without treating its harness as an incumbent.

        Initial-boundary selection is deliberately causal: a leaf is admitted
        to B0 only after a strictly positive paired pass-rate delta. Neutral
        and negative probes are excluded. Crashes, harness-load failures, and
        invalid modifications permanently remove the touched leaf from all
        later boundary expansion. The orchestrator restores the immutable
        initial harness after this evidence is persisted.
        """
        leaf_ids = list(
            self.state.get("candidate_leaves", {}).get(candidate_id, []) or []
        )
        if not leaf_ids:
            return []
        observations = list(getattr(candidate, "observations", ()) or ())
        latest = observations[-1] if observations else None
        delta = (
            float(getattr(latest, "global_delta", 0.0))
            if latest is not None
            else None
        )
        crashed = self._candidate_crashed(candidate)
        harness_load_failure = self._candidate_harness_load_failed(candidate)
        harness_load_failure_reason = (
            self._candidate_harness_load_failure_reason(candidate)
        )
        invalid_modification = latest is None and status_value in {
            "rejected",
            "rolled_back",
        }
        hard_failure = crashed or harness_load_failure or invalid_modification
        if hard_failure:
            outcome = "hard_error"
        elif status_value == "champion" and delta is not None and delta > 0.0:
            outcome = "positive"
        elif delta is not None and delta < 0.0:
            outcome = "negative"
        elif delta is not None:
            outcome = "neutral"
        else:
            outcome = "invalid"

        tested = set(self.state.get("exploration_tested_leaf_ids", []))
        exposed = set(self.state.get("exploration_exposed_leaf_ids", []))
        hard_locked = set(self.state.get("permanently_locked_leaf_ids", []))
        evidence = self.state.setdefault("evidence", {})
        outcomes = self.state.setdefault("selection_outcomes", {})
        batch = int(self.state.get("stream_batches_seen", 0))
        active_unit_id = self.state.get("active_probe_unit_id")
        active_unit_members = set(
            self.state.get("active_probe_unit_leaf_ids", [])
        )
        if len(active_unit_members) > 1 and not active_unit_members.issubset(
            set(leaf_ids)
        ):
            missing = sorted(active_unit_members - set(leaf_ids))
            self.state.setdefault("history", []).append(
                {
                    "event": "initial_boundary_probe_incomplete",
                    "candidate_id": candidate_id,
                    "probe_unit_id": active_unit_id,
                    "changed_leaf_ids": sorted(leaf_ids),
                    "missing_leaf_ids": missing,
                    "probe_harness_retained": False,
                }
            )
            return [
                "discarded incomplete dependency-closed creation probe unit; missing "
                + ", ".join(missing)
            ]
        outcome_leaf_ids = (
            sorted(active_unit_members) if active_unit_members else sorted(leaf_ids)
        )
        for leaf_id in outcome_leaf_ids:
            tested.add(leaf_id)
            exposed.add(leaf_id)
            if hard_failure:
                hard_locked.add(leaf_id)
            item = evidence.setdefault(leaf_id, _empty_evidence())
            item["last_touched_batch"] = batch
            if outcome == "positive":
                item["successful_uses"] = int(item.get("successful_uses", 0)) + 1
                item["validated_outcome_score"] = int(
                    item.get("validated_outcome_score", 0)
                ) + 1
                item["last_effective_batch"] = batch
            elif outcome in {"negative", "invalid", "hard_error"}:
                item["failed_uses"] = int(item.get("failed_uses", 0)) + 1
                penalty = self.policy.crash_penalty if hard_failure else 1
                item["validated_outcome_score"] = int(
                    item.get("validated_outcome_score", 0)
                ) - penalty
            if hard_failure:
                item["crash_count"] = int(item.get("crash_count", 0)) + 1
            self._refresh_effective_score(item)
            outcomes[leaf_id] = {
                "candidate_id": candidate_id,
                "status": status_value,
                "outcome": outcome,
                "global_delta": delta,
                "crashed": crashed,
                "harness_load_failure": harness_load_failure,
                "harness_load_failure_reason": harness_load_failure_reason,
                "invalid_modification": invalid_modification,
                "iteration": getattr(candidate, "source_iteration", None),
                "probe_unit_id": active_unit_id,
            }

        if active_unit_id:
            tested_units = set(
                self.state.get("exploration_tested_probe_unit_ids", [])
            )
            tested_units.add(str(active_unit_id))
            self.state["exploration_tested_probe_unit_ids"] = sorted(tested_units)
            self.state.setdefault("probe_unit_outcomes", {})[
                str(active_unit_id)
            ] = {
                "primary_leaf_id": self.state.get(
                    "active_probe_primary_leaf_id"
                ),
                "member_leaf_ids": outcome_leaf_ids,
                "candidate_id": candidate_id,
                "status": status_value,
                "outcome": outcome,
                "global_delta": delta,
            }

        self.state["exploration_tested_leaf_ids"] = sorted(tested)
        self.state["exploration_exposed_leaf_ids"] = sorted(exposed)
        self.state["permanently_locked_leaf_ids"] = sorted(hard_locked)
        self.state.setdefault("history", []).append(
            {
                "event": "initial_boundary_probe_completed",
                "candidate_id": candidate_id,
                "leaf_ids": sorted(leaf_ids),
                "probe_unit_id": active_unit_id,
                "probe_unit_leaf_ids": outcome_leaf_ids,
                "status": status_value,
                "outcome": outcome,
                "global_delta": delta,
                "crashed": crashed,
                "harness_load_failure": harness_load_failure,
                "harness_load_failure_reason": harness_load_failure_reason,
                "invalid_modification": invalid_modification,
                "probe_harness_retained": False,
            }
        )
        return [
            "recorded discarded initial-boundary probe: "
            f"{outcome} ({delta if delta is not None else 'no paired delta'}) for "
            + ", ".join(sorted(leaf_ids))
        ]

    def _apply_candidate_outcome(
        self, candidate_id: str, candidate_or_status: Any
    ) -> list[str]:
        status = getattr(candidate_or_status, "status", candidate_or_status)
        status_value = getattr(status, "value", status)
        if status_value not in _FINAL_CANDIDATE_STATUSES:
            return []
        processed = self.state.setdefault("processed_candidate_outcomes", {})
        if candidate_id in processed:
            return []
        if getattr(candidate_or_status, "evaluation_error", None):
            processed[candidate_id] = "invalid_evaluation"
            return []
        reward = self._candidate_reward(candidate_or_status)
        hard_failure = (
            self._candidate_crashed(candidate_or_status)
            or self._candidate_harness_load_failed(candidate_or_status)
            or not getattr(candidate_or_status, "observations", ())
        )
        outcome = (
            "failure" if hard_failure else
            "success" if reward > 0 else "negative" if reward < 0 else "neutral"
        )
        processed[candidate_id] = outcome
        fingerprint = self.state.get("candidate_fingerprints", {}).get(candidate_id)
        if fingerprint:
            self.state.setdefault("fingerprint_outcomes", {})[
                fingerprint
            ] = outcome
        if self.selecting_initial_boundary:
            return self._apply_selection_probe_outcome(
                candidate_id=candidate_id,
                candidate=candidate_or_status,
                status_value=str(status_value),
            )
        active = set(self.state.get("active_leaf_ids", []))
        probationary = set(self.state.get("probationary_leaf_ids", []))
        evidence = self.state.setdefault("evidence", {})
        crashed = self._candidate_crashed(candidate_or_status)
        harness_load_failure = self._candidate_harness_load_failed(
            candidate_or_status
        )
        harness_load_failure_reason = (
            self._candidate_harness_load_failure_reason(candidate_or_status)
        )
        boundary_frozen = self.boundary_is_frozen
        reward = (
            -self.policy.crash_penalty
            if crashed or harness_load_failure
            else reward
        )
        batch = int(self.state.get("stream_batches_seen", 0))
        touched: list[str] = []
        emergency_removed: list[str] = []
        promoted: list[str] = []
        for leaf_id in self.state.get("candidate_leaves", {}).get(candidate_id, []):
            item = evidence.setdefault(leaf_id, _empty_evidence())
            touched.append(leaf_id)
            if self.policy.two_stage_enabled and not boundary_frozen:
                tested = set(self.state.get("exploration_tested_leaf_ids", []))
                tested.add(leaf_id)
                self.state["exploration_tested_leaf_ids"] = sorted(tested)
            item["last_touched_batch"] = batch
            if crashed or harness_load_failure:
                item["validated_outcome_score"] = int(
                    item.get("validated_outcome_score", 0)
                ) + reward
                self._refresh_effective_score(item)
                item["crash_count"] = int(item.get("crash_count", 0)) + 1
                if boundary_frozen:
                    continue
                active.discard(leaf_id)
                probationary.discard(leaf_id)
                item["probationary_since_update"] = None
                item["probationary_since_iteration"] = None
                item["cooldown_until_update"] = int(
                    self.state.get("boundary_updates", 0)
                ) + self.policy.cooldown_updates
                emergency_removed.append(leaf_id)
                continue

            item["validated_outcome_score"] = int(
                item.get("validated_outcome_score", 0)
            ) + reward
            observations = getattr(candidate_or_status, "observations", ()) or ()
            if observations and self.policy.contraction_window is not None:
                trials = item.setdefault("paired_trials", [])
                trial_key = self.state.get("candidate_leaf_fingerprints", {}).get(
                    candidate_id, {}
                ).get(leaf_id) or fingerprint or candidate_id
                # One current vote per actual leaf edit. Re-observation refreshes
                # that vote instead of preserving a stale failure or multiplying
                # the sample count. Every raw observation remains in control state.
                trials[:] = [trial for trial in trials if trial["trial_key"] != trial_key]
                trials.append({
                    "trial_key": trial_key, "candidate_id": candidate_id,
                    "reward": reward, "global_delta": observations[-1].global_delta,
                    "coedited_leaf_ids": self.state.get("candidate_leaves", {}).get(candidate_id, []),
                })
                del trials[:-self.policy.contraction_window]
            self._refresh_effective_score(item)
            if reward > 0:
                item["successful_uses"] = int(item.get("successful_uses", 0)) + 1
                item["last_effective_batch"] = batch
                item["inactivity_updates"] = 0
            elif reward < 0:
                item["failed_uses"] = int(item.get("failed_uses", 0)) + 1

            if leaf_id in probationary and reward > 0:
                probationary.discard(leaf_id)
                active.add(leaf_id)
                item["probationary_since_update"] = None
                item["probationary_since_iteration"] = None
                promoted.append(leaf_id)
        self.state["active_leaf_ids"] = sorted(active)
        self.state["probationary_leaf_ids"] = sorted(probationary)
        events: list[str] = []
        if touched:
            self.state.setdefault("history", []).append(
                {
                    "event": "candidate_leaf_scores_updated",
                    "candidate_id": candidate_id,
                    "status": status_value,
                    "reward": reward,
                    "crashed": crashed,
                    "harness_load_failure": harness_load_failure,
                    "harness_load_failure_reason": harness_load_failure_reason,
                    "leaf_ids": sorted(touched),
                }
            )
        if emergency_removed:
            events.append(
                "emergency-contracted crashed leaf/leaves: "
                + ", ".join(sorted(emergency_removed))
            )
        if promoted:
            events.append(
                "promoted successful probationary leaf/leaves: "
                + ", ".join(sorted(promoted))
            )
        return events

    def prepare_stream_batch(
        self,
        *,
        iteration: int,
        leaves: dict[str, AtomicLeaf],
        evaluation_role: str | None = None,
    ) -> list[str]:
        """Open the current global boundary without controller diagnosis."""
        if not self.enabled or evaluation_role not in {None, "stream"}:
            return []
        self.initialize_or_reconcile(leaves, iteration=iteration)
        prepared = self.state.setdefault("prepared_stream_iterations", {})
        iteration_key = str(iteration)
        if iteration_key in prepared:
            return []

        batch = int(self.state.get("stream_batches_seen", 0)) + 1
        self.state["stream_batches_seen"] = batch
        prepared[iteration_key] = batch
        if self.phase == "harness_evolution":
            formal_batch = int(self.state.get("formal_stream_batches_seen", 0)) + 1
            self.state["formal_stream_batches_seen"] = formal_batch
            self.state.setdefault("prepared_formal_iterations", {})[
                iteration_key
            ] = formal_batch
        globally_editable = self.global_editable_leaf_ids
        # Bound idempotency metadata without losing recent resume information.
        if len(prepared) > 100:
            for key in sorted(prepared, key=lambda value: int(value))[:-100]:
                del prepared[key]
        self._save()
        return [
            f"prepared direct boundary for batch {batch}: "
            f"{len(globally_editable)} editable leaves"
        ]

    def formal_iteration_for(self, iteration: int) -> int:
        """Return the formal-evolution clock; selection probes map to zero."""
        try:
            return int(
                self.state.get("prepared_formal_iterations", {}).get(
                    str(iteration), 0
                )
            )
        except (TypeError, ValueError):
            return 0

    def admit_agent_expansion_leaves(
        self,
        *,
        iteration: int,
        leaf_ids: Iterable[str],
        reason: str,
        leaves: dict[str, AtomicLeaf],
        evaluation_role: str | None = None,
    ) -> list[str]:
        """Apply the read-only agent's incremental expansion decision.

        The decision can admit zero, one, or several frozen atoms for the next
        iteration without resetting accumulated B_t. Invalid, already-editable,
        cooldown, and over-limit IDs are ignored explicitly.
        """
        if not self.enabled or evaluation_role not in {None, "stream"}:
            return []
        if self.boundary_is_frozen:
            return [
                "ignored boundary expansion because two-stage exploration is "
                "complete and B* is frozen"
            ]
        events = self.prepare_stream_batch(
            iteration=iteration,
            leaves=leaves,
            evaluation_role=evaluation_role,
        )
        requested = list(dict.fromkeys(str(item).strip() for item in leaf_ids))
        requested = [item for item in requested if item]
        limit = self.policy.max_expand_per_update

        active = set(self.state.get("active_leaf_ids", []))
        probationary = set(self.state.get("probationary_leaf_ids", []))
        update_no = int(self.state.get("boundary_updates", 0))
        eligible_for_frontier = [
            leaf_id
            for leaf_id, leaf in leaves.items()
            if leaf.mutability == LeafMutability.EVOLVABLE
            and leaf_id not in active
            and leaf_id not in probationary
            and leaf_id
            not in set(self.state.get("permanently_locked_leaf_ids", []))
            and update_no
            >= int(
                (self.state.get("evidence", {}).get(leaf_id, {}) or {}).get(
                    "cooldown_until_update", 0
                )
            )
        ]
        exploration_frontier = set(
            self._exploration_frontier(eligible_for_frontier)
        )
        has_untested_frontier = bool(
            exploration_frontier
            and any(
                leaf_id
                not in set(self.state.get("exploration_tested_leaf_ids", []))
                for leaf_id in exploration_frontier
            )
        )
        admitted: list[str] = []
        admitted_units = 0
        rejected: list[str] = []
        over_limit = 0
        for leaf_id in requested:
            leaf = leaves.get(leaf_id)
            if leaf is None or leaf.mutability != LeafMutability.EVOLVABLE:
                rejected.append(f"{leaf_id} (unknown/non-evolvable)")
                continue
            unit_members = sorted(
                dependency_closed_leaf_ids([leaf_id], leaves)
            )
            unavailable: list[str] = []
            for member_id in unit_members:
                member = leaves.get(member_id)
                evidence = self.state.get("evidence", {}).get(member_id, {}) or {}
                if member is None or member.mutability != LeafMutability.EVOLVABLE:
                    unavailable.append(f"{member_id} unknown/non-evolvable")
                elif member_id in set(
                    self.state.get("permanently_locked_leaf_ids", [])
                ):
                    unavailable.append(f"{member_id} permanently locked")
                elif update_no < int(evidence.get("cooldown_until_update", 0)):
                    unavailable.append(f"{member_id} cooldown")
            if unavailable:
                rejected.append(f"{leaf_id} ({'; '.join(unavailable)})")
                continue
            new_members = [
                member_id
                for member_id in unit_members
                if member_id not in active and member_id not in probationary
            ]
            if not new_members:
                rejected.append(f"{leaf_id} (already editable)")
                continue
            if (
                self.selecting_initial_boundary
                and has_untested_frontier
                and not set(unit_members) & exploration_frontier
            ):
                rejected.append(f"{leaf_id} (not in current exploration frontier)")
                continue
            if admitted_units >= limit:
                rejected.append(f"{leaf_id} (over expansion limit)")
                over_limit += 1
                continue
            admitted_units += 1
            for member_id in new_members:
                probationary.add(member_id)
                if self.policy.two_stage_enabled:
                    exposed = set(
                        self.state.get("exploration_exposed_leaf_ids", [])
                    )
                    exposed.add(member_id)
                    self.state["exploration_exposed_leaf_ids"] = sorted(exposed)
                item = self.state.setdefault("evidence", {}).setdefault(
                    member_id, _empty_evidence()
                )
                # A new boundary hypothesis gets a clean probation score.
                # Historical success/failure/crash counters remain auditable.
                item["score"] = 0
                item["validated_outcome_score"] = 0
                item["paired_trials"] = []
                item["inactivity_penalty"] = 0
                item["probationary_since_update"] = update_no
                item["probationary_since_iteration"] = iteration
                item["inactivity_updates"] = 0
                item["last_inactivity_penalty_update"] = update_no
                admitted.append(member_id)

        self.state["probationary_leaf_ids"] = sorted(probationary)
        batch = int(
            self.state.get("prepared_stream_iterations", {}).get(
                str(iteration), self.state.get("stream_batches_seen", 0)
            )
        )
        self.state.setdefault("history", []).append(
            {
                "iteration": iteration,
                "stream_batch": batch,
                "boundary_update": update_no,
                "event": "agent_boundary_review",
                "requested_leaf_ids": requested,
                "admitted_leaf_ids": admitted,
                "rejected_targets": rejected,
                "reason": reason[:1000],
                "active_leaf_ids": sorted(active),
                "probationary_leaf_ids": sorted(probationary),
            }
        )
        self._save()
        if over_limit:
            events.append(
                f"ignored {over_limit} eligible boundary-review target(s) "
                f"above max_expand_per_update={limit}"
            )
        if admitted:
            events.append(
                "expanded into probationary B_t for the next iteration: "
                + ", ".join(admitted)
            )
        else:
            events.append("boundary review kept B_t unchanged")
        if rejected:
            events.append("ignored boundary-review targets: " + ", ".join(rejected))
        return events

    def finalize_stream_batch(
        self,
        *,
        iteration: int,
        leaves: dict[str, AtomicLeaf],
        selected_leaf_ids: Iterable[str] = (),
        evaluation_role: str | None = None,
    ) -> list[str]:
        """Record the actual diff and periodically contract low-score leaves.

        Only stream/discovery batches advance boundary time.  Probation and
        held-out batches therefore cannot silently age the optimization
        surface. Expansion is owned exclusively by the post-outcome review.
        """
        if not self.enabled or evaluation_role not in {None, "stream"}:
            return []
        events = self.prepare_stream_batch(
            iteration=iteration,
            leaves=leaves,
            evaluation_role=evaluation_role,
        )
        finalized = {
            int(value) for value in self.state.get("finalized_stream_iterations", [])
        }
        if iteration in finalized:
            return events
        batch = int(
            self.state.get("prepared_stream_iterations", {}).get(
                str(iteration), self.state.get("stream_batches_seen", 0)
            )
        )
        evolvable = {
            leaf_id
            for leaf_id, leaf in leaves.items()
            if leaf.mutability == LeafMutability.EVOLVABLE
        }
        evidence = self.state.setdefault("evidence", {})
        selected = sorted(set(selected_leaf_ids) & evolvable)
        for leaf_id in selected:
            item = evidence.setdefault(leaf_id, _empty_evidence())
            item["last_touched_batch"] = batch

        if self.selecting_initial_boundary:
            active_unit_id = self.state.get("active_probe_unit_id")
            tested_units = set(
                self.state.get("exploration_tested_probe_unit_ids", [])
            )
            if active_unit_id and active_unit_id not in tested_units:
                members = sorted(
                    set(self.state.get("active_probe_unit_leaf_ids", []))
                    & evolvable
                )
                permanently_locked = set(
                    self.state.get("permanently_locked_leaf_ids", [])
                )
                permanently_locked.update(members)
                self.state["permanently_locked_leaf_ids"] = sorted(
                    permanently_locked
                )
                tested = set(
                    self.state.get("exploration_tested_leaf_ids", [])
                )
                tested.update(members)
                self.state["exploration_tested_leaf_ids"] = sorted(tested)
                tested_units.add(str(active_unit_id))
                self.state["exploration_tested_probe_unit_ids"] = sorted(
                    tested_units
                )
                for leaf_id in members:
                    self.state.setdefault("selection_outcomes", {})[leaf_id] = {
                        "candidate_id": None,
                        "status": "rejected",
                        "outcome": "hard_error",
                        "global_delta": None,
                        "crashed": False,
                        "harness_load_failure": False,
                        "invalid_modification": True,
                        "iteration": iteration,
                        "probe_unit_id": active_unit_id,
                    }
                self.state.setdefault("probe_unit_outcomes", {})[
                    str(active_unit_id)
                ] = {
                    "primary_leaf_id": self.state.get(
                        "active_probe_primary_leaf_id"
                    ),
                    "member_leaf_ids": members,
                    "candidate_id": None,
                    "status": "rejected",
                    "outcome": "hard_error",
                    "global_delta": None,
                }
                self.state.setdefault("history", []).append(
                    {
                        "event": "initial_boundary_probe_completed",
                        "candidate_id": None,
                        "leaf_ids": members,
                        "probe_unit_id": active_unit_id,
                        "probe_unit_leaf_ids": members,
                        "status": "rejected",
                        "outcome": "hard_error",
                        "global_delta": None,
                        "crashed": False,
                        "harness_load_failure": False,
                        "invalid_modification": True,
                        "probe_harness_retained": False,
                    }
                )
                events.append(
                    "permanently locked one-shot initial-boundary probe that "
                    f"produced no admissible candidate: {active_unit_id}"
                )
            tested = set(self.state.get("exploration_tested_leaf_ids", [])) & evolvable
            units = self._probe_units(leaves)
            tested_units = set(
                self.state.get("exploration_tested_probe_unit_ids", [])
            )
            if tested_units == {unit.unit_id for unit in units}:
                events.extend(
                    self._freeze_explored_boundary(iteration=iteration, leaves=leaves)
                )
            else:
                if batch >= self.policy.exploration_max_stream_batches:
                    missing = [
                        unit.unit_id
                        for unit in units
                        if unit.unit_id not in tested_units
                    ]
                    raise RuntimeError(
                        "Initial-boundary discovery exhausted its configured "
                        "probe budget before full probe-unit coverage: tested "
                        f"{len(tested_units)}/{len(units)}; missing "
                        + ", ".join(missing)
                    )
                next_unit = self._next_probe_unit(leaves)
                if next_unit is None:
                    raise RuntimeError(
                        "Initial-boundary discovery has uncovered raw leaves but "
                        "no remaining probe unit"
                    )
                self._activate_probe_unit(next_unit)
                events.append(
                    "advanced initial-boundary probe unit: "
                    f"tested {len(tested_units)}/{len(units)}; next "
                    f"{next_unit.unit_id} ("
                    + ", ".join(next_unit.member_leaf_ids)
                    + ")"
                )
            finalized.add(iteration)
            self.state["finalized_stream_iterations"] = sorted(finalized)[-100:]
            self._save()
            return events

        if batch - int(self.state.get("last_update_stream_batch", 0)) >= (
            self.policy.update_interval_stream_batches
        ) and not self.boundary_is_frozen:
            events.extend(self._update_boundary(iteration=iteration, leaves=leaves))
        if not self.boundary_is_frozen:
            events.extend(self._expire_probationary_by_iteration(iteration=iteration))
        finalized.add(iteration)
        self.state["finalized_stream_iterations"] = sorted(finalized)[-100:]
        self._save()
        return events

    def _freeze_explored_boundary(
        self,
        *,
        iteration: int,
        leaves: dict[str, AtomicLeaf],
    ) -> list[str]:
        """Select B0 from non-regressing probes and enter formal evolution."""
        if not self.selecting_initial_boundary:
            return []
        all_evolvable = sorted(
            leaf_id
            for leaf_id, leaf in leaves.items()
            if leaf.mutability == LeafMutability.EVOLVABLE
        )
        probe_units = self._probe_units(leaves)
        probe_leaf_ids = {
            leaf_id
            for unit in probe_units
            for leaf_id in unit.member_leaf_ids
        }
        evolvable = sorted(set(all_evolvable) & probe_leaf_ids)
        evidence = self.state.setdefault("evidence", {})
        tested = set(self.state.get("exploration_tested_leaf_ids", [])) & set(
            evolvable
        )
        required_tested = math.ceil(
            len(evolvable) * self.policy.exploration_target_fraction
        )
        if len(tested) < required_tested:
            raise RuntimeError(
                "Cannot freeze two-stage boundary before required exploration "
                f"coverage: tested {len(tested)}/{len(evolvable)} leaves"
            )

        outcomes = self.state.get("selection_outcomes", {}) or {}
        probe_unit_ids = {unit.unit_id for unit in probe_units}
        tested_probe_unit_ids = sorted(
            set(self.state.get("exploration_tested_probe_unit_ids", []))
            & probe_unit_ids
        )
        hard_locked = set(self.state.get("permanently_locked_leaf_ids", []))
        selected = {
            leaf_id
            for leaf_id in tested
            if (outcomes.get(leaf_id, {}) or {}).get("outcome") == "positive"
            and leaf_id not in hard_locked
        }
        selected_ids = sorted(selected)
        if not selected_ids and not self.selection_probe_worker:
            raise RuntimeError(
                "Selected initial-boundary selection failure: no leaf produced "
                "paired_global_delta > 0"
            )
        task_schedule_audit = self._task_schedule_audit_snapshot()
        transition = {
            "iteration": iteration,
            "stream_batch": int(self.state.get("stream_batches_seen", 0)),
            "from_phase": "boundary_selection",
            "to_phase": "harness_evolution",
            "selection": {
                "qualified_leaf_ids": selected_ids,
                "fallback_leaf_ids": [],
                "excluded_leaf_ids": sorted(set(evolvable) - selected),
                "permanently_locked_leaf_ids": sorted(hard_locked),
                "probe_outcomes": outcomes,
                "probe_unit_outcomes": self.state.get(
                    "probe_unit_outcomes", {}
                ),
                "criteria": {
                    "paired_global_delta": "> 0",
                    "probe_harness_retained": False,
                    "full_leaf_coverage_required": True,
                    "probe_task_count": self.policy.selection_probe_task_count,
                },
            },
            "coverage": {
                "universe_count": len(evolvable),
                "probe_unit_count": len(probe_units),
                "tested_probe_unit_ids": tested_probe_unit_ids,
                "untested_probe_unit_ids": sorted(
                    probe_unit_ids - set(tested_probe_unit_ids)
                ),
                "exposed_leaf_ids": sorted(
                    set(self.state.get("exploration_exposed_leaf_ids", []))
                ),
                "tested_leaf_ids": sorted(
                    set(self.state.get("exploration_tested_leaf_ids", []))
                ),
                "untested_leaf_ids": sorted(set(evolvable) - tested),
                "target_fraction": self.policy.exploration_target_fraction,
                "stopped_at_max_batches": int(
                    self.state.get("stream_batches_seen", 0)
                )
                >= self.policy.exploration_max_stream_batches,
            },
            "selected_initial_leaf_ids": selected_ids,
            "locked_leaf_ids": (
                selected_ids
                if self.policy.post_selection_boundary_mode == "fixed"
                else []
            ),
            "post_selection_boundary_mode": (
                self.policy.post_selection_boundary_mode
            ),
        }
        if task_schedule_audit is not None:
            transition["task_schedule"] = task_schedule_audit
        self.state["phase"] = "harness_evolution"
        self.state["selected_initial_leaf_ids"] = selected_ids
        self.state["locked_leaf_ids"] = (
            selected_ids
            if self.policy.post_selection_boundary_mode == "fixed"
            else []
        )
        self.state["active_leaf_ids"] = selected_ids
        self.state["probationary_leaf_ids"] = []
        self.state["phase_transition"] = transition
        self.state.setdefault("history", []).append(
            {"event": "two_stage_boundary_frozen", **transition}
        )
        artifact = self.exp_dir / "initial_boundary_selection.json"
        temporary = artifact.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(transition, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        temporary.replace(artifact)
        return [
            "completed exhaustive initial-boundary selection and formed B0: "
            + ", ".join(selected_ids)
        ]

    def _task_schedule_audit_snapshot(self) -> dict[str, Any] | None:
        """Capture discovery task identities without coupling to the scheduler."""
        path = self.exp_dir / "task_schedule.json"
        if not path.exists():
            return None
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Cannot audit initial-boundary task schedule {path}: {exc}"
            ) from exc
        reservations = state.get("reservations", {}) or {}
        selection_reservations = []
        for physical_iteration, raw in sorted(
            reservations.items(), key=lambda item: int(item[0])
        ):
            if raw.get("schedule_phase") != "selection":
                continue
            selection_reservations.append(
                {
                    "physical_iteration": int(physical_iteration),
                    "cursor_before": int(raw.get("cursor_before", 0)),
                    "cursor_after": int(raw.get("cursor_after", 0)),
                    "task_ids": [
                        str(task_id) for task_id in raw.get("task_ids", [])
                    ],
                }
            )
        return {
            "schedule_seed": str(state.get("schedule_seed", "")),
            "manifest_sha256": str(state.get("manifest_sha256", "")),
            "selection_cursor": int(state.get("selection_cursor", 0)),
            "selection_epoch": int(state.get("selection_epoch", 0)),
            "formal_stream_cursor": int(state.get("stream_cursor", 0)),
            "formal_stream_epoch": int(state.get("stream_epoch", 0)),
            "selection_reservations": selection_reservations,
        }

    def _expire_probationary_by_iteration(self, *, iteration: int) -> list[str]:
        """Expire an unvalidated admission after a bounded stream lease."""
        if self.policy.max_probation_updates is None:
            return []
        probationary = set(self.state.get("probationary_leaf_ids", []))
        evidence = self.state.setdefault("evidence", {})
        update_no = int(self.state.get("boundary_updates", 0))
        expired: list[str] = []
        for leaf_id in sorted(probationary):
            item = evidence.setdefault(leaf_id, _empty_evidence())
            since = item.get("probationary_since_iteration")
            if since is None:
                # A legacy state without admission history gets a fresh but
                # finite lease instead of expiring immediately on resume.
                item["probationary_since_iteration"] = iteration
                continue
            if iteration - int(since) < self.policy.max_probation_updates:
                continue
            probationary.remove(leaf_id)
            item["probationary_since_iteration"] = None
            item["probationary_since_update"] = None
            item["cooldown_until_update"] = update_no + self.policy.cooldown_updates
            expired.append(leaf_id)
        if not expired:
            return []
        self.state["probationary_leaf_ids"] = sorted(probationary)
        self.state.setdefault("history", []).append(
            {
                "iteration": iteration,
                "stream_batch": int(self.state.get("stream_batches_seen", 0)),
                "boundary_update": update_no,
                "event": "probation_expired_by_iteration",
                "max_probation_iterations": self.policy.max_probation_updates,
                "expired_probationary_leaf_ids": expired,
                "active_leaf_ids": sorted(self.state.get("active_leaf_ids", [])),
                "probationary_leaf_ids": sorted(probationary),
            }
        )
        return [
            f"expired unvalidated probationary leaf {leaf_id} after "
            f"{self.policy.max_probation_updates} stream iterations"
            for leaf_id in expired
        ]

    def _contraction_evidence(self, item: dict[str, Any]) -> dict[str, Any]:
        if self.policy.contraction_window is None:
            score = int(item.get("validated_outcome_score", 0))
            failures = int(item.get("failed_uses", 0))
            return {
                "basis": "lifetime", "score": score, "negative_trials": failures,
                "eligible": score < self.policy.contract_score_threshold
                and (self.policy.contraction_min_failures == 1 or failures >= self.policy.contraction_min_failures),
            }
        trials = (item.get("paired_trials", []) or [])[-self.policy.contraction_window:]
        score = sum(int(trial["reward"]) for trial in trials)
        failures = sum(int(trial["reward"]) < 0 for trial in trials)
        return {
            "basis": "recent_distinct_candidates", "score": score,
            "negative_trials": failures, "trial_count": len(trials),
            "candidate_ids": [trial["candidate_id"] for trial in trials],
            "eligible": failures >= self.policy.contraction_min_failures
            and score < self.policy.contract_score_threshold,
        }

    def _update_boundary(
        self,
        *,
        iteration: int,
        leaves: dict[str, AtomicLeaf],
    ) -> list[str]:
        update_no = int(self.state.get("boundary_updates", 0)) + 1
        self.state["boundary_updates"] = update_no
        current_batch = int(self.state.get("stream_batches_seen", 0))
        previous_update_batch = int(self.state.get("last_update_stream_batch", 0))
        self.state["last_update_stream_batch"] = current_batch
        active = set(self.state.get("active_leaf_ids", []))
        probationary = set(self.state.get("probationary_leaf_ids", []))
        evidence = self.state.setdefault("evidence", {})
        events: list[str] = []

        score_changes: list[dict[str, Any]] = []
        for leaf_id in sorted((active | probationary) & set(leaves)):
            item = evidence.setdefault(leaf_id, _empty_evidence())
            if int(item.get("last_effective_batch", 0)) > previous_update_batch:
                item["inactivity_updates"] = 0
            else:
                item["inactivity_updates"] = int(item.get("inactivity_updates", 0)) + 1
            if (
                self.policy.inactivity_penalty_updates is not None
                and int(item.get("inactivity_updates", 0))
                >= self.policy.inactivity_penalty_updates
            ):
                before = int(item.get("score", 0))
                item["inactivity_penalty"] = int(
                    item.get("inactivity_penalty", 0)
                ) + 1
                self._refresh_effective_score(item)
                item["inactivity_updates"] = 0
                item["last_inactivity_penalty_update"] = update_no
                score_changes.append(
                    {"leaf_id": leaf_id, "from": before, "to": item["score"]}
                )

        admitted = active | probationary
        contractable: list[
            tuple[int, int, int, str, tuple[str, ...]]
        ] = []
        for unit in self._probe_units(leaves):
            member_ids = tuple(
                leaf_id for leaf_id in unit.member_leaf_ids if leaf_id in admitted
            )
            if not member_ids:
                continue
            member_evidence = [
                evidence.setdefault(leaf_id, _empty_evidence())
                for leaf_id in member_ids
            ]
            qualified = [
                summary for item in member_evidence
                if (summary := self._contraction_evidence(item))["eligible"]
            ]
            if not qualified:
                continue
            lowest_score = min(summary["score"] for summary in qualified)
            contractable.append(
                (
                    lowest_score,
                    min(
                        int(item.get("last_effective_batch", 0))
                        for item in member_evidence
                    ),
                    min(
                        int(item.get("last_touched_batch", 0))
                        for item in member_evidence
                    ),
                    unit.unit_id,
                    member_ids,
                )
            )
        contractable.sort(key=lambda value: value[:4])
        contracted: list[str] = []
        contracted_units: list[str] = []
        contraction_evidence: dict[str, Any] = {}
        for score, _, _, unit_id, member_ids in contractable[
            : self.policy.max_contract_per_update
        ]:
            contracted_units.append(unit_id)
            contraction_evidence[unit_id] = {
                leaf_id: self._contraction_evidence(evidence[leaf_id])
                for leaf_id in member_ids
            }
            for leaf_id in member_ids:
                active.discard(leaf_id)
                probationary.discard(leaf_id)
                item = evidence[leaf_id]
                item["probationary_since_update"] = None
                item["probationary_since_iteration"] = None
                item["cooldown_until_update"] = (
                    update_no + self.policy.cooldown_updates
                )
                contracted.append(leaf_id)
            events.append(
                "periodically contracted low-score probe unit "
                f"{unit_id} (score={score}): " + ", ".join(member_ids)
            )

        self.state["active_leaf_ids"] = sorted(active)
        self.state["probationary_leaf_ids"] = sorted(probationary)
        self.state.setdefault("history", []).append(
            {
                "iteration": iteration,
                "stream_batch": current_batch,
                "boundary_update": update_no,
                "event": "boundary_updated",
                "score_changes": score_changes,
                "expired_probationary_leaf_ids": [],
                "contracted_leaf_ids": contracted,
                "contracted_probe_unit_ids": contracted_units,
                "contraction_evidence": contraction_evidence,
                "changes": events,
                "active_leaf_ids": sorted(active),
                "probationary_leaf_ids": sorted(probationary),
            }
        )
        return events


def restore_dynamic_boundary_state(exp_dir: Path, start_iteration: int) -> bool:
    """Restore B_t to the exact snapshot at the beginning of an iteration."""
    state_path = exp_dir / "modification_boundary_state.json"
    snapshot = (
        exp_dir
        / "runs"
        / f"iteration_{start_iteration:03d}"
        / "input"
        / "modification_boundary_state.json"
    )
    if snapshot.exists():
        shutil.copy2(snapshot, state_path)
        return True
    if start_iteration <= 1 and state_path.exists():
        state_path.unlink()
        return True
    if state_path.exists():
        raise RuntimeError(
            "Cannot resume the dynamic modification boundary exactly: missing "
            f"snapshot {snapshot}"
        )
    return False
