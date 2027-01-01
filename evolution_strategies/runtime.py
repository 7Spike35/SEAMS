"""Thin orchestration facade for atomic boundaries and stability control.

`evolve.py` owns the experiment phases.  This facade owns the stateful atomic
evolution sub-loop so leaf indexing, probation, and rollback do not leak into
the top-level CLI orchestrator.
"""

from __future__ import annotations

import json
import copy
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import yaml

from .boundary import changed_paths, snapshot_workspace
from .dynamic_boundary import DynamicBoundaryController
from .experiment_state import restore_workspace_snapshot
from .free_selection import RETIRED_CHANGE_REJECTION_PREFIX, reserve_probe_visits
from .leaves import (
    AtomicLeaf,
    LeafMutability,
    build_fixed_leaf_schema,
    deserialize_leaf_index,
    diff_workspaces_against_schema,
    index_workspace,
    materialize_fixed_leaf_index,
    serialize_leaf_index,
)
from .manifests import (
    save_controller_manifest,
)
from .stability import (
    INCUMBENT_STATUSES,
    CandidateStatus,
    EvolutionController,
    EvolutionDecision,
    StabilityPolicy,
)


@dataclass
class CandidateRegistration:
    candidate_id: str | None = None
    status: str | None = None
    leaf_count: int = 0
    leaf_ids: list[str] = field(default_factory=list)
    restored: bool = False
    reason: str | None = None


class AtomicEvolutionRuntime:
    def __init__(self, config: dict[str, Any], exp_dir: Path):
        self.exp_dir = exp_dir
        free_selection_worker = (
            config.get("_free_initial_boundary_worker", {}) or {}
        )
        self.free_selection_worker = (
            dict(free_selection_worker)
            if isinstance(free_selection_worker, dict)
            else {}
        )
        # Initial-boundary discovery is full-open over the atomic ontology.
        # Retired leaves are removed from the model-facing inventory, but the
        # complete fixed schema remains controller-owned for diff attribution.
        self.hide_atomic_inventory = False
        self.free_selection_blocked_leaf_ids = {
            str(item)
            for item in (
                free_selection_worker.get("blocked_leaf_ids", [])
                if isinstance(free_selection_worker, dict)
                else []
            )
        }
        self.config = config.get("evolution_control", {}) or {}
        self.enabled = bool(self.config.get("enabled", False))
        self.policy = StabilityPolicy.from_config(config)
        self.controller = EvolutionController(exp_dir, self.policy)
        self.dynamic_boundary = DynamicBoundaryController(config, exp_dir)
        if self.policy.acceptance_mode == "cumulative" and (
            not self.dynamic_boundary.enabled
            or not (config.get("experiment", {}) or {}).get("same_iteration_validation")
        ):
            raise ValueError("cumulative evolution requires a boundary and same-iteration paired validation")
        self.schema_path = exp_dir / "atomic_leaf_schema.json"
        if self.dynamic_boundary.enabled and not self.policy.enabled:
            raise ValueError(
                "evolution_control.dynamic_boundary requires stability control "
                "so every workspace change is quarantined before evaluation"
            )
        strategy = config.get("evolution_strategy", {}).get("type")
        if self.dynamic_boundary.enabled and strategy not in {None, "full"}:
            raise ValueError(
                "evolution_control.dynamic_boundary is only valid for full evolution"
            )
        if self.dynamic_boundary.policy.initial_boundary_mode == "selected":
            experiment = config.get("experiment", {}) or {}
            if not bool(experiment.get("same_iteration_validation", False)):
                raise ValueError(
                    "selected initial-boundary discovery requires paired "
                    "experiment.same_iteration_validation=true"
                )

    def _load_or_create_schema(self, snapshot_dir: Path) -> dict[str, AtomicLeaf]:
        """Load the experiment coordinate system, splitting only once."""
        if self.schema_path.exists():
            try:
                payload = json.loads(self.schema_path.read_text(encoding="utf-8"))
                schema = deserialize_leaf_index(payload)
            except (OSError, UnicodeError, ValueError, TypeError, json.JSONDecodeError) as exc:
                raise RuntimeError(
                    f"Atomic leaf schema is unreadable: {self.schema_path}: {exc}"
                ) from exc
            if not schema:
                raise RuntimeError(f"Atomic leaf schema is empty: {self.schema_path}")
            return schema
        initial_snapshot = (
            self.exp_dir / "runs" / "iteration_001" / "input" / "workspace"
        )
        schema_root = initial_snapshot if initial_snapshot.exists() else snapshot_dir
        schema = build_fixed_leaf_schema(schema_root)
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        temporary = self.schema_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(serialize_leaf_index(schema), ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.schema_path)
        return schema

    def index_snapshot(
        self,
        input_dir: Path,
        snapshot_dir: Path,
        *,
        iteration: int = 1,
    ) -> dict[str, AtomicLeaf] | None:
        if not self.enabled and not self.dynamic_boundary.enabled:
            return None
        schema = self._load_or_create_schema(snapshot_dir)
        current = index_workspace(snapshot_dir)
        self.dynamic_boundary.migrate_permissions_to_fixed_schema(schema, current)
        leaves = materialize_fixed_leaf_index(schema, current)
        # Structural atoms exist only for the internal collateral-edit guard.
        # Keeping them out of the agent-facing inventory makes B_t describe the
        # actual behavioral search space instead of implementation scaffolding.
        behavior_leaves = {
            leaf_id: leaf
            for leaf_id, leaf in leaves.items()
            if leaf.mutability == LeafMutability.EVOLVABLE
            and leaf_id not in self.free_selection_blocked_leaf_ids
        }
        (input_dir / "atomic_leaves.json").write_text(
            json.dumps(
                serialize_leaf_index(behavior_leaves),
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        if self.free_selection_worker:
            # This file gives atomic tools an explicit full-open permission
            # view without initializing DynamicBoundaryController or inventing
            # an exploration B_t. The only exclusions are already retired or
            # permanently locked leaves carried from prior isolated probes.
            eligible = sorted(behavior_leaves)
            (input_dir / "modification_boundary.json").write_text(
                json.dumps(
                    {
                        "schema_version": "free-selection-1",
                        "iteration": iteration,
                        "phase": "initial_boundary_full_open_exploration",
                        "boundary_kind": "none",
                        "frontier_is_write_boundary": False,
                        "soft_frontier_leaf_ids": list(
                            self.free_selection_worker.get(
                                "soft_frontier_leaf_ids", []
                            )
                            or []
                        ),
                        "visited_leaf_ids": list(
                            self.free_selection_worker.get(
                                "visited_leaf_ids", []
                            )
                            or []
                        ),
                        "leaf_universe_count": int(
                            self.free_selection_worker.get(
                                "leaf_universe_count", len(eligible)
                            )
                            or 0
                        ),
                        "active_leaf_ids": eligible,
                        "probationary_leaf_ids": [],
                        "editable_leaf_ids": eligible,
                        "retired_leaf_ids": sorted(
                            self.free_selection_blocked_leaf_ids
                        ),
                    },
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            return leaves
        self.dynamic_boundary.snapshot(input_dir, leaves, iteration=iteration)
        return leaves

    def modification_boundary_context(
        self, leaves: dict[str, AtomicLeaf] | None
    ) -> dict[str, Any] | None:
        if not leaves:
            return None
        return self.dynamic_boundary.query_context(leaves)

    def initialize_boundary_from_probation_baseline(
        self,
        *,
        leaves: dict[str, AtomicLeaf] | None,
        iteration: int,
        stats: dict[str, Any],
        input_dir: Path | None = None,
    ) -> set[str]:
        if not leaves or not self.dynamic_boundary.enabled:
            return set()
        total_score = float(
            stats.get("n_total")
            or (
                int(stats.get("n_pass", 0))
                + int(stats.get("n_fail", 0))
                + int(stats.get("n_exception", 0))
            )
        )
        selected = self.dynamic_boundary.initialize_from_probation_baseline(
            leaves,
            iteration=iteration,
            score=float(stats.get("n_pass", 0)),
            total_score=total_score,
        )
        if input_dir is not None:
            self.dynamic_boundary.refresh_public_snapshot(
                input_dir, leaves, iteration=iteration
            )
        return selected

    def prepare_boundary_batch(
        self,
        *,
        iteration: int,
        input_dir: Path,
        leaves: dict[str, AtomicLeaf] | None,
        evaluation_role: str | None = None,
    ) -> list[str]:
        if not leaves:
            return []
        events = self.dynamic_boundary.prepare_stream_batch(
            iteration=iteration,
            leaves=leaves,
            evaluation_role=evaluation_role,
        )
        if events:
            self.dynamic_boundary.refresh_public_snapshot(
                input_dir, leaves, iteration=iteration
            )
        return events

    def admit_agent_boundary_expansion(
        self,
        *,
        iteration: int,
        input_dir: Path,
        leaves: dict[str, AtomicLeaf] | None,
        leaf_ids: Iterable[str],
        reason: str,
        evaluation_role: str | None,
    ) -> list[str]:
        if not leaves:
            return []
        events = self.dynamic_boundary.admit_agent_expansion_leaves(
            iteration=iteration,
            leaf_ids=leaf_ids,
            reason=reason,
            leaves=leaves,
            evaluation_role=evaluation_role,
        )
        self.dynamic_boundary.refresh_public_snapshot(
            input_dir, leaves, iteration=iteration
        )
        return events

    def observe(
        self,
        iteration: int,
        stats: dict[str, Any],
        diff: dict[str, Any] | None,
        *,
        paired_boundary_evidence: bool = False,
        allow_same_iteration: bool = False,
    ) -> EvolutionDecision:
        decision = self.controller.observe_evaluation(
            iteration,
            stats,
            diff,
            allow_same_iteration=allow_same_iteration,
            allow_retention=not self.dynamic_boundary.selecting_initial_boundary,
        )
        boundary_events = (
            self.dynamic_boundary.sync_candidate_outcomes(
                self.controller.state.candidates
            )
            if paired_boundary_evidence
            else []
        )
        for event in boundary_events:
            print(f"[dynamic-boundary] {event}", flush=True)
        return decision

    @contextmanager
    def paired_validation_guard(self, *, iteration: int, workspace_dir: Path):
        """Never leave an unvalidated edit installed after an interrupted run."""
        controller_before = copy.deepcopy(self.controller.state)
        boundary_before = copy.deepcopy(self.dynamic_boundary.state)
        try:
            yield
        except BaseException as exc:
            # Undo any partially published controller/boundary decision too.
            self.controller.state = controller_before
            self.dynamic_boundary.state = boundary_before
            if not restore_workspace_snapshot(self.exp_dir, workspace_dir, iteration):
                raise RuntimeError("Aborted paired evaluation could not restore its input harness") from exc
            reason = f"Paired evaluation aborted: {type(exc).__name__}: {exc}"
            decision = self.controller.invalidate_evaluation(iteration, reason)
            self.dynamic_boundary.sync_candidate_outcomes(self.controller.state.candidates)
            self.controller.mark_rolled_back(decision.candidate_id, iteration)
            result_path = self.exp_dir / "runs" / f"iteration_{iteration:03d}" / "validation" / "result.json"
            result_path.parent.mkdir(parents=True, exist_ok=True)
            result_path.write_text(json.dumps({
                "candidate_id": decision.candidate_id, "action": "rollback",
                "evaluation_valid": False, "reason": reason,
                "resume_iteration": iteration,
            }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            raise

    def discard_initial_boundary_probe(
        self,
        *,
        iteration: int,
        workspace_dir: Path,
        baseline_stats: dict[str, Any],
    ) -> str:
        """Restore H0 after a selection probe while retaining leaf evidence."""
        if not restore_workspace_snapshot(self.exp_dir, workspace_dir, 1):
            raise RuntimeError(
                "Initial-boundary probe completed but iteration-1 H0 snapshot "
                "could not be restored"
            )
        self.controller.reset_after_discarded_probe(
            iteration=iteration,
            baseline_iteration=1,
            baseline_stats=baseline_stats,
        )
        return (
            "discarded probe harness and restored immutable iteration-1 H0; "
            "leaf evidence retained"
        )

    def apply_buffer_decision(
        self,
        *,
        iteration: int,
        workspace_dir: Path,
        decision: EvolutionDecision,
    ) -> str | None:
        if not self.policy.enabled or not decision.freeze_evolution:
            return None
        if decision.action in {"promote", "retain"}:
            return (
                f"Candidate {decision.action} completed. Continue with the next discovery batch."
            )
        if decision.rollback_iteration is None:
            return (
                "Stability probation: kept the Challenger byte-for-byte unchanged "
                f"for another validation window. {decision.reason}"
            )
        restored = restore_workspace_snapshot(
            self.exp_dir, workspace_dir, decision.rollback_iteration
        )
        if not restored:
            raise RuntimeError(
                "Stability gate rejected the Challenger but failed to restore "
                f"Champion iteration {decision.rollback_iteration}"
            )
        if decision.candidate_id:
            self.controller.mark_rolled_back(decision.candidate_id, iteration)
        return (
            "Stability gate rejected the Challenger and restored Champion "
            f"iteration {decision.rollback_iteration}: {decision.reason}"
        )

    def register_produced_candidate(
        self,
        *,
        iteration: int,
        stats: dict[str, Any],
        snapshot_dir: Path,
        workspace_dir: Path,
        baseline_stats: dict[str, Any] | None = None,
    ) -> CandidateRegistration:
        if not self.policy.enabled:
            return CandidateRegistration()
        raw_changes = changed_paths(
            snapshot_workspace(snapshot_dir), snapshot_workspace(workspace_dir)
        )
        if not raw_changes:
            return CandidateRegistration()
        try:
            schema = self._load_or_create_schema(snapshot_dir)
            leaf_changes = diff_workspaces_against_schema(
                snapshot_dir,
                workspace_dir,
                schema,
            )
        except (OSError, UnicodeError, ValueError, yaml.YAMLError) as exc:
            reason = (
                "Candidate could not be indexed into atomic leaves: "
                f"{type(exc).__name__}: {exc}"
            )
            return self._reject_uncontrolled_candidate(
                iteration=iteration,
                stats=stats,
                reason=reason,
                leaf_changes=[],
                raw_changes=raw_changes,
                workspace_dir=workspace_dir,
                baseline_stats=baseline_stats,
                force_rollback=self.dynamic_boundary.enabled,
            )
        blocked_changes = sorted(
            {
                change.leaf_id
                for change in leaf_changes
                if change.leaf_id in self.free_selection_blocked_leaf_ids
            }
        )
        ledger = self.free_selection_worker.get("wave_visit_ledger")
        if ledger and not blocked_changes:
            # Peers may have claimed the last visit since this worker started.
            # Reject a conflicting diff as a whole, without a hard-error lock.
            blocked_changes = reserve_probe_visits(
                Path(ledger),
                (
                    change.leaf_id
                    for change in leaf_changes
                    if change.leaf_id in schema
                    and schema[change.leaf_id].mutability == LeafMutability.EVOLVABLE
                ),
                visit_cap=int(self.free_selection_worker["max_modifications_per_leaf"]),
            )
        if blocked_changes:
            # Retired IDs are removed from the atomic inventory and guarded at
            # tool-call time. Recheck the completed semantic diff as a final
            # fail-closed barrier before paired validation.
            reason = (
                RETIRED_CHANGE_REJECTION_PREFIX
                + " containing retired or fully reserved regions: "
                + ", ".join(blocked_changes)
            )
            return self._reject_uncontrolled_candidate(
                iteration=iteration,
                stats=stats,
                reason=reason,
                leaf_changes=leaf_changes,
                raw_changes=raw_changes,
                workspace_dir=workspace_dir,
                baseline_stats=baseline_stats,
                force_rollback=True,
            )
        if self.free_selection_worker:
            non_evolvable_changes = sorted(
                {
                    change.leaf_id
                    for change in leaf_changes
                    if schema.get(change.leaf_id) is None
                    or schema[change.leaf_id].mutability
                    != LeafMutability.EVOLVABLE
                }
            )
            if non_evolvable_changes:
                reason = (
                    "Free-selection fixed-schema violation: candidate changed "
                    "structural or otherwise non-evolvable atoms: "
                    + ", ".join(non_evolvable_changes)
                )
                return self._reject_uncontrolled_candidate(
                    iteration=iteration,
                    stats=stats,
                    reason=reason,
                    leaf_changes=leaf_changes,
                    raw_changes=raw_changes,
                    workspace_dir=workspace_dir,
                    baseline_stats=baseline_stats,
                    force_rollback=True,
                )
        boundary_reason = self.dynamic_boundary.workspace_violation_reason(
            snapshot_dir,
            workspace_dir,
            leaf_changes,
            schema,
        )
        if boundary_reason:
            return self._reject_uncontrolled_candidate(
                iteration=iteration,
                stats=stats,
                reason=boundary_reason,
                leaf_changes=leaf_changes,
                raw_changes=raw_changes,
                workspace_dir=workspace_dir,
                baseline_stats=baseline_stats,
                force_rollback=True,
            )
        incomplete_probe_reason = (
            self.dynamic_boundary.selection_probe_incomplete_reason(
                leaf_changes
            )
        )
        if incomplete_probe_reason:
            return self._reject_uncontrolled_candidate(
                iteration=iteration,
                stats=stats,
                reason=incomplete_probe_reason,
                leaf_changes=leaf_changes,
                raw_changes=raw_changes,
                workspace_dir=workspace_dir,
                baseline_stats=baseline_stats,
                force_rollback=True,
            )
        candidate_fingerprint = self.dynamic_boundary.candidate_fingerprint(
            leaf_changes
        )
        repetition_reason = self.dynamic_boundary.candidate_repetition_reason(
            candidate_fingerprint
        )
        if repetition_reason:
            return self._reject_uncontrolled_candidate(
                iteration=iteration,
                stats=stats,
                reason=repetition_reason,
                leaf_changes=leaf_changes,
                raw_changes=raw_changes,
                workspace_dir=workspace_dir,
                baseline_stats=baseline_stats,
                force_rollback=True,
                candidate_fingerprint=candidate_fingerprint,
            )
        if not leaf_changes:
            reason = (
                "Workspace changed without any indexed atomic leaf change: "
                + ", ".join(sorted(raw_changes)[:5])
            )
            return self._reject_uncontrolled_candidate(
                iteration=iteration,
                stats=stats,
                reason=reason,
                leaf_changes=leaf_changes,
                raw_changes=raw_changes,
                workspace_dir=workspace_dir,
                baseline_stats=baseline_stats,
            )
        manifest, _ = save_controller_manifest(
            self.exp_dir,
            iteration=iteration,
            leaf_changes=leaf_changes,
            stats=stats,
        )
        comparison_stats = baseline_stats or stats
        candidate = self.controller.register_candidate(
            manifest,
            baseline_iteration=iteration,
            baseline_pass_rate=float(comparison_stats["pass_rate"]),
            baseline_task_results=dict(comparison_stats.get("task_results", {})),
            baseline_exception_count=int(comparison_stats.get("n_exception", 0)),
            baseline_k=int(comparison_stats.get("k", 1)),
            leaf_changes=leaf_changes,
        )
        if candidate is None:
            return CandidateRegistration()
        registration = CandidateRegistration(
            candidate_id=candidate.candidate_id,
            status=candidate.status.value,
            leaf_count=len(candidate.leaf_ids),
            leaf_ids=list(candidate.leaf_ids),
            reason=candidate.rejection_reason,
        )
        self.dynamic_boundary.register_candidate(
            candidate.candidate_id,
            candidate.leaf_ids,
            candidate.status,
            fingerprint=candidate_fingerprint,
            leaf_fingerprints={
                change.leaf_id: self.dynamic_boundary.candidate_fingerprint([change])
                for change in leaf_changes
            },
        )
        if (
            candidate.status == CandidateStatus.REJECTED
            and self.policy.auto_rollback
            and restore_workspace_snapshot(self.exp_dir, workspace_dir, iteration)
        ):
            self.controller.mark_rolled_back(candidate.candidate_id, iteration)
            registration.restored = True
            registration.status = CandidateStatus.ROLLED_BACK.value
        return registration

    def _reject_uncontrolled_candidate(
        self,
        *,
        iteration: int,
        stats: dict[str, Any],
        reason: str,
        leaf_changes: list[Any],
        raw_changes: set[str],
        workspace_dir: Path,
        baseline_stats: dict[str, Any] | None = None,
        force_rollback: bool = False,
        candidate_fingerprint: str | None = None,
    ) -> CandidateRegistration:
        comparison_stats = baseline_stats or stats
        candidate = self.controller.register_rejected_candidate(
            iteration=iteration,
            baseline_pass_rate=float(comparison_stats["pass_rate"]),
            baseline_task_results=dict(comparison_stats.get("task_results", {})),
            baseline_exception_count=int(comparison_stats.get("n_exception", 0)),
            reason=reason,
            leaf_changes=leaf_changes,
            changed_paths=raw_changes,
        )
        registration = CandidateRegistration(
            candidate_id=candidate.candidate_id,
            status=candidate.status.value,
            leaf_count=len(candidate.leaf_ids),
            leaf_ids=list(candidate.leaf_ids),
            reason=reason,
        )
        self.dynamic_boundary.register_candidate(
            candidate.candidate_id,
            candidate.leaf_ids,
            candidate.status,
            fingerprint=(
                candidate_fingerprint
                or self.dynamic_boundary.candidate_fingerprint(leaf_changes)
            ),
        )
        should_restore = force_rollback or self.policy.auto_rollback
        if should_restore:
            restored = restore_workspace_snapshot(
                self.exp_dir, workspace_dir, iteration
            )
            if restored:
                self.controller.mark_rolled_back(candidate.candidate_id, iteration)
                registration.restored = True
                registration.status = CandidateStatus.ROLLED_BACK.value
            elif force_rollback:
                raise RuntimeError(
                    "Fail-closed dynamic boundary rollback could not restore "
                    f"iteration {iteration} snapshot: {reason}"
                )
        return registration

    def finalize_boundary_batch(
        self,
        *,
        iteration: int,
        leaves: dict[str, AtomicLeaf] | None,
        selected_leaf_ids: list[str] | None = None,
        evaluation_role: str | None = None,
    ) -> list[str]:
        if not leaves:
            return []
        return self.dynamic_boundary.finalize_stream_batch(
            iteration=iteration,
            leaves=leaves,
            selected_leaf_ids=selected_leaf_ids or [],
            evaluation_role=evaluation_role,
        )


def rollback_atomic_metadata(exp_dir: Path, start_iteration: int) -> None:
    """Rewind controller state when an experiment resumes."""
    state_path = exp_dir / "evolution_control.json"
    if state_path.exists():
        try:
            raw = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw = None
        if isinstance(raw, dict):
            candidates = raw.get("candidates", {}) or {}
            retained: dict[str, Any] = {}
            for candidate_id, candidate in candidates.items():
                if int(candidate.get("source_iteration", 0)) >= start_iteration:
                    continue
                observations = [
                    item
                    for item in candidate.get("observations", [])
                    if int(item.get("iteration", 0)) < start_iteration
                ]
                candidate["observations"] = observations
                transitions = [
                    item
                    for item in raw.get("transitions", [])
                    if item.get("candidate_id") == candidate_id
                    and int(item.get("iteration", 0)) < start_iteration
                ]
                if transitions:
                    candidate["status"] = transitions[-1]["to"]
                candidate["probation_successes"] = sum(
                    1 for item in observations if item.get("passed_gate")
                )
                retained[candidate_id] = candidate
            raw["candidates"] = retained
            raw["transitions"] = [
                item
                for item in raw.get("transitions", [])
                if int(item.get("iteration", 0)) < start_iteration
            ]
            active_id = raw.get("active_candidate_id")
            if active_id not in retained or retained.get(active_id, {}).get("status") not in {
                CandidateStatus.CHALLENGER.value,
                CandidateStatus.PROBATION.value,
            }:
                raw["active_candidate_id"] = None
            champion_candidate_id = raw.get("champion_candidate_id")
            if champion_candidate_id not in retained:
                champion_transitions = [
                    item
                    for item in raw["transitions"]
                    if item.get("to") in INCUMBENT_STATUSES
                    and item.get("candidate_id") in retained
                ]
                raw["champion_candidate_id"] = (
                    champion_transitions[-1].get("candidate_id")
                    if champion_transitions
                    else None
                )
            if int(raw.get("champion_iteration") or 0) >= start_iteration:
                champion_transitions = [
                    item
                    for item in raw["transitions"]
                    if item.get("to") in INCUMBENT_STATUSES
                ]
                if champion_transitions:
                    latest = champion_transitions[-1]
                    raw["champion_iteration"] = latest["iteration"]
                    raw["champion_candidate_id"] = latest.get("candidate_id")
                    champion = retained.get(latest.get("candidate_id"), {})
                    observations = champion.get("observations", [])
                    raw["champion_pass_rate"] = (
                        observations[-1].get("pass_rate") if observations else None
                    )
                else:
                    raw["champion_iteration"] = None
                    raw["champion_pass_rate"] = None
                    raw["champion_candidate_id"] = None
            current_champion_id = raw.get("champion_candidate_id")
            for candidate_id, candidate in retained.items():
                if (
                    candidate_id != current_champion_id
                    and candidate.get("status") in INCUMBENT_STATUSES
                ):
                    candidate["status"] = CandidateStatus.RETIRED.value
            state_path.write_text(
                json.dumps(raw, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
