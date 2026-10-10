"""Buffered Champion/Challenger control for stable Harness evolution."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Iterable

from .leaves import LeafChange, LeafMutability


_FLOAT_TOLERANCE = 1e-9


def validate_paired_stats(
    stats: dict[str, Any], expected_tasks: Iterable[str], *, expected_k: int = 1,
) -> None:
    """Reject incomplete or infrastructure-contaminated paired measurements."""
    expected = set(expected_tasks)
    results = stats.get("task_results", {}) or {}
    if not expected or set(results) != expected:
        raise ValueError("Paired evaluation requires complete paired task identities")
    if int(stats.get("n_total", len(results))) != len(expected):
        raise ValueError("Paired evaluation task count does not match its results")
    if any(value not in {"pass", "fail", "exception"} for value in results.values()):
        raise ValueError("Paired evaluation contains an unknown task result")
    for outcome in ("pass", "fail", "exception"):
        count = stats.get(f"n_{outcome}")
        if count is not None and count != sum(value == outcome for value in results.values()):
            raise ValueError("Paired evaluation summary disagrees with its task results")
    rate = float(stats.get("pass_rate", float("nan")))
    if not math.isfinite(rate) or not 0 <= rate <= 1:
        raise ValueError("Paired evaluation pass rate must be finite and in [0, 1]")
    if expected_k == 1 and "n_pass" in stats and abs(rate - stats["n_pass"] / len(expected)) > _FLOAT_TOLERANCE:
        raise ValueError("Paired evaluation pass rate disagrees with its task results")
    if int(stats.get("k", expected_k)) != expected_k:
        raise ValueError("Paired evaluation changed the rollout count")
    counts = stats.get("trial_counts")
    if counts is None and expected_k > 1:
        counts = {task: record.get("total") for task, record in stats.get("per_task_rollouts", {}).items()}
    if counts is not None and (
        set(counts) != expected or any(count != expected_k for count in counts.values())
    ):
        raise ValueError("Paired evaluation has missing or duplicate task rollouts")
    if stats.get("infrastructure_error_tasks"):
        raise ValueError("Paired evaluation has infrastructure errors; retry this iteration")
    if stats.get("invalid_result_tasks"):
        raise ValueError("Paired evaluation has unfinished trials or invalid/missing rewards")


class CandidateStatus(StrEnum):
    PROPOSED = "proposed"
    QUARANTINE = "quarantine"
    CHALLENGER = "challenger"
    PROBATION = "probation"
    CHAMPION = "champion"
    RETAINED = "retained"
    REJECTED = "rejected"
    ROLLED_BACK = "rolled_back"
    TOMBSTONED = "tombstoned"
    RETIRED = "retired"


INCUMBENT_STATUSES = {CandidateStatus.CHAMPION, CandidateStatus.RETAINED}


@dataclass(frozen=True)
class StabilityPolicy:
    enabled: bool = False
    acceptance_mode: str = "gated"
    probation_windows: int = 2
    max_leaf_changes: int | None = 3
    max_independent_hypotheses: int | None = 1
    max_regressed_tasks: int | None = 1
    max_exception_increase: int | None = 4
    max_global_regression: float = 0.0
    min_global_improvement: float = 0.05
    min_fixed_tasks: int = 1
    require_leaf_targets: bool = False
    auto_rollback: bool = False

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "StabilityPolicy":
        raw = config.get("evolution_control", {}) or {}
        stability = raw.get("stability", {}) or {}
        mode = str(stability.get("acceptance_mode", "gated"))
        if mode not in {"gated", "cumulative"}:
            raise ValueError("stability.acceptance_mode must be gated or cumulative")
        if mode == "cumulative" and int(stability.get("probation_windows", 1)) != 1:
            raise ValueError("cumulative evolution requires one paired observation per edit")
        return cls(
            enabled=bool(raw.get("enabled", False) and stability.get("enabled", True)),
            acceptance_mode=mode,
            probation_windows=max(1, int(stability.get("probation_windows", 1 if mode == "cumulative" else 2))),
            max_leaf_changes=(
                None
                if stability.get("max_leaf_changes", 3) is None
                else max(1, int(stability.get("max_leaf_changes", 3)))
            ),
            max_independent_hypotheses=(
                None if stability.get("max_independent_hypotheses", 1) is None
                else max(1, int(stability.get("max_independent_hypotheses", 1)))
            ),
            max_regressed_tasks=(
                None
                if stability.get("max_regressed_tasks", 1) is None
                else max(0, int(stability.get("max_regressed_tasks", 1)))
            ),
            max_exception_increase=(
                None
                if stability.get("max_exception_increase", 4) is None
                else max(0, int(stability.get("max_exception_increase", 4)))
            ),
            max_global_regression=max(
                0.0, float(stability.get("max_global_regression", 0.0))
            ),
            min_global_improvement=float(
                stability.get("min_global_improvement", 0.05)
            ),
            min_fixed_tasks=max(0, int(stability.get("min_fixed_tasks", 1))),
            require_leaf_targets=bool(stability.get("require_leaf_targets", False)),
            auto_rollback=bool(stability.get("auto_rollback", False)),
        )


@dataclass
class CandidateObservation:
    iteration: int
    pass_rate: float
    global_delta: float
    fixed_tasks: list[str]
    regressed_tasks: list[str]
    passed_gate: bool
    reason: str
    exception_count: int = 0
    exception_delta: int = 0
    harness_load_failure: bool = False
    harness_load_failure_reason: str | None = None


@dataclass
class CandidateRecord:
    candidate_id: str
    source_iteration: int
    baseline_iteration: int
    baseline_pass_rate: float
    baseline_task_results: dict[str, str]
    change_ids: list[str]
    leaf_ids: list[str]
    failure_patterns: list[str]
    baseline_exception_count: int = 0
    status: CandidateStatus = CandidateStatus.PROPOSED
    probation_successes: int = 0
    observations: list[CandidateObservation] = field(default_factory=list)
    rejection_reason: str | None = None
    evaluation_error: str | None = None
    baseline_k: int = 1

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CandidateRecord":
        return cls(
            candidate_id=str(data["candidate_id"]),
            source_iteration=int(data["source_iteration"]),
            baseline_iteration=int(data["baseline_iteration"]),
            baseline_pass_rate=float(data["baseline_pass_rate"]),
            baseline_task_results=dict(data.get("baseline_task_results", {})),
            change_ids=list(data.get("change_ids", [])),
            leaf_ids=list(data.get("leaf_ids", [])),
            failure_patterns=list(data.get("failure_patterns", [])),
            baseline_exception_count=int(data.get("baseline_exception_count", 0)),
            status=CandidateStatus(data.get("status", CandidateStatus.PROPOSED)),
            probation_successes=int(data.get("probation_successes", 0)),
            observations=[CandidateObservation(**item) for item in data.get("observations", [])],
            rejection_reason=data.get("rejection_reason"),
            evaluation_error=data.get("evaluation_error"),
            baseline_k=int(data.get("baseline_k", 1)),
        )


@dataclass
class EvolutionControlState:
    schema_version: str = "0.3"
    champion_iteration: int | None = None
    champion_pass_rate: float | None = None
    champion_candidate_id: str | None = None
    active_candidate_id: str | None = None
    candidates: dict[str, CandidateRecord] = field(default_factory=dict)
    transitions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "champion_iteration": self.champion_iteration,
            "champion_pass_rate": self.champion_pass_rate,
            "champion_candidate_id": self.champion_candidate_id,
            "active_candidate_id": self.active_candidate_id,
            "candidates": {
                key: value.to_dict() for key, value in sorted(self.candidates.items())
            },
            "transitions": self.transitions,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvolutionControlState":
        candidates = {
            key: CandidateRecord.from_dict(value)
            for key, value in (data.get("candidates", {}) or {}).items()
        }
        transitions = list(data.get("transitions", []))
        champion_candidate_id = data.get("champion_candidate_id")
        if champion_candidate_id is None:
            champion_candidate_id = next(
                (
                    item.get("candidate_id")
                    for item in reversed(transitions)
                    if item.get("to") in INCUMBENT_STATUSES
                    and item.get("candidate_id") in candidates
                ),
                None,
            )
        # State written before schema 0.2 left every previously promoted
        # Candidate marked as Champion. Keep only the latest one current.
        if champion_candidate_id is not None:
            for candidate_id, candidate in candidates.items():
                if (
                    candidate_id != champion_candidate_id
                    and candidate.status in INCUMBENT_STATUSES
                ):
                    candidate.status = CandidateStatus.RETIRED
        return cls(
            schema_version="0.3",
            champion_iteration=data.get("champion_iteration"),
            champion_pass_rate=data.get("champion_pass_rate"),
            champion_candidate_id=champion_candidate_id,
            active_candidate_id=data.get("active_candidate_id"),
            candidates=candidates,
            transitions=transitions,
        )


@dataclass(frozen=True)
class EvolutionDecision:
    action: str
    reason: str
    freeze_evolution: bool = False
    rollback_iteration: int | None = None
    target_confirmed: bool = False
    candidate_id: str | None = None


def _manifest_leaf_ids(manifest: dict[str, Any]) -> set[str]:
    result: set[str] = set()
    for change in manifest.get("changes", []) or []:
        single = change.get("target_leaf_id")
        if single:
            result.add(str(single))
        for key in ("target_leaf_ids", "leaf_ids"):
            for value in change.get(key, []) or []:
                result.add(str(value))
        for target in change.get("targets", []) or []:
            if isinstance(target, str):
                result.add(target)
            elif isinstance(target, dict) and target.get("leaf_id"):
                result.add(str(target["leaf_id"]))
    return result


def _candidate_id(manifest: dict[str, Any], leaf_ids: Iterable[str]) -> str:
    explicit = manifest.get("proposal_id") or manifest.get("candidate_id")
    if explicit:
        return str(explicit)
    payload = json.dumps(
        {
            "iteration": manifest.get("iteration"),
            "changes": manifest.get("changes", []),
            "leaf_ids": sorted(leaf_ids),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return f"actor-candidate-{manifest.get('iteration', 0):03d}-{digest}"


class EvolutionController:
    """Persisted stability controller with expansion/convergence buffers."""

    def __init__(self, exp_dir: Path, policy: StabilityPolicy):
        self.exp_dir = exp_dir
        self.policy = policy
        self.path = exp_dir / "evolution_control.json"
        self.state = self._load()

    def _load(self) -> EvolutionControlState:
        if not self.path.exists():
            return EvolutionControlState()
        try:
            return EvolutionControlState.from_dict(
                json.loads(self.path.read_text(encoding="utf-8"))
            )
        except (OSError, json.JSONDecodeError, KeyError, ValueError, TypeError) as exc:
            raise RuntimeError(f"Evolution control state is unreadable: {self.path}") from exc

    def save(self) -> None:
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(self.state.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.path)

    def _transition(
        self,
        candidate: CandidateRecord,
        status: CandidateStatus,
        *,
        iteration: int,
        reason: str,
    ) -> None:
        old = candidate.status
        candidate.status = status
        self.state.transitions.append(
            {
                "iteration": iteration,
                "candidate_id": candidate.candidate_id,
                "from": old.value,
                "to": status.value,
                "reason": reason,
            }
        )

    def bootstrap_champion(self, iteration: int, stats: dict[str, Any]) -> None:
        if self.state.champion_iteration is None:
            self.state.champion_iteration = iteration
            self.state.champion_pass_rate = float(stats.get("pass_rate", 0.0))
            self.state.transitions.append(
                {
                    "iteration": iteration,
                    "candidate_id": None,
                    "from": None,
                    "to": CandidateStatus.CHAMPION.value,
                    "reason": "Bootstrapped incumbent Champion",
                }
            )
            self.save()

    def reset_after_discarded_probe(
        self,
        *,
        iteration: int,
        baseline_iteration: int,
        baseline_stats: dict[str, Any],
    ) -> None:
        """Restore controller ownership to the immutable pre-probe harness.

        Candidate records and their observations remain durable evidence for
        initial-boundary selection, but none of the probe harnesses is allowed
        to become the incumbent used by formal evolution.
        """
        active_id = self.state.active_candidate_id
        champion_id = self.state.champion_candidate_id
        for candidate in self.state.candidates.values():
            if candidate.status in INCUMBENT_STATUSES:
                candidate.status = CandidateStatus.RETIRED
        self.state.active_candidate_id = None
        self.state.champion_candidate_id = None
        self.state.champion_iteration = baseline_iteration
        self.state.champion_pass_rate = float(baseline_stats.get("pass_rate", 0.0))
        self.state.transitions.append(
            {
                "iteration": iteration,
                "candidate_id": active_id or champion_id,
                "from": "selection_probe",
                "to": CandidateStatus.CHAMPION.value,
                "reason": (
                    "Discarded initial-boundary probe and restored immutable "
                    "initial harness"
                ),
                "baseline_iteration": baseline_iteration,
            }
        )
        self.save()

    def register_candidate(
        self,
        manifest: dict[str, Any],
        *,
        baseline_iteration: int,
        baseline_pass_rate: float,
        baseline_task_results: dict[str, str] | None = None,
        baseline_exception_count: int = 0,
        baseline_k: int = 1,
        leaf_changes: Iterable[LeafChange] = (),
    ) -> CandidateRecord | None:
        if not self.policy.enabled or not manifest.get("changes"):
            return None
        explicit_leaf_ids = _manifest_leaf_ids(manifest)
        changed_leaf_ids = {change.leaf_id for change in leaf_changes}
        leaf_ids = explicit_leaf_ids | changed_leaf_ids
        candidate_id = _candidate_id(manifest, leaf_ids)
        if candidate_id in self.state.candidates:
            return self.state.candidates[candidate_id]

        changes = list(manifest.get("changes", []))
        record = CandidateRecord(
            candidate_id=candidate_id,
            source_iteration=int(manifest.get("iteration", baseline_iteration)),
            baseline_iteration=baseline_iteration,
            baseline_pass_rate=float(baseline_pass_rate),
            baseline_task_results=dict(baseline_task_results or {}),
            change_ids=[
                str(item.get("id") or item.get("change_id") or f"change-{index}")
                for index, item in enumerate(changes, start=1)
            ],
            leaf_ids=sorted(leaf_ids),
            failure_patterns=sorted(
                {
                    str(item.get("failure_pattern"))
                    for item in changes
                    if item.get("failure_pattern")
                }
            ),
            baseline_exception_count=max(0, int(baseline_exception_count)),
            baseline_k=baseline_k,
            status=CandidateStatus.QUARANTINE,
        )
        self.state.candidates[candidate_id] = record

        reason: str | None = None
        episodic_state_changes = [
            change
            for change in leaf_changes
            if change.mutability == LeafMutability.EPISODIC_STATE
        ]
        structural_changes = [
            change
            for change in leaf_changes
            if change.mutability == LeafMutability.STRUCTURAL
        ]
        if episodic_state_changes:
            preview = ", ".join(
                sorted(change.leaf_id for change in episodic_state_changes)[:5]
            )
            reason = (
                f"Frozen episodic state changed: {len(episodic_state_changes)} "
                f"short-term memory state leaves: {preview}"
            )
        elif structural_changes:
            preview = ", ".join(
                sorted(change.leaf_id for change in structural_changes)[:5]
            )
            reason = (
                f"Frozen structural guard changed: {len(structural_changes)} "
                f"non-evolvable atoms: {preview}"
            )
        elif self.policy.require_leaf_targets and not explicit_leaf_ids:
            reason = "Manifest does not declare target atomic leaves"
        elif self.policy.require_leaf_targets and (
            undeclared := changed_leaf_ids - explicit_leaf_ids
        ):
            preview = ", ".join(sorted(undeclared)[:5])
            reason = (
                f"Atomic boundary violation: {len(undeclared)} changed leaves "
                f"were not declared in target_leaf_ids: {preview}"
            )
        elif (
            self.policy.max_leaf_changes is not None
            and len(leaf_ids) > self.policy.max_leaf_changes
        ):
            reason = (
                f"Trust region exceeded: {len(leaf_ids)} leaves changed, "
                f"limit is {self.policy.max_leaf_changes}"
            )
        hypothesis_ids = {
            str(item.get("change_set_id") or item.get("hypothesis_id") or item.get("id") or index)
            for index, item in enumerate(changes, start=1)
        }
        if (
            reason is None
            and self.policy.max_independent_hypotheses is not None
            and len(hypothesis_ids) > self.policy.max_independent_hypotheses
        ):
            reason = (
                f"Trust region exceeded: {len(hypothesis_ids)} independent hypotheses, "
                f"limit is {self.policy.max_independent_hypotheses}"
            )

        if reason:
            record.rejection_reason = reason
            self._transition(
                record,
                CandidateStatus.REJECTED,
                iteration=record.source_iteration,
                reason=reason,
            )
        else:
            self._transition(
                record,
                CandidateStatus.CHALLENGER,
                iteration=record.source_iteration,
                reason="Static validation and trust-region checks passed",
            )
        self.state.active_candidate_id = candidate_id
        self.save()
        return record

    def register_rejected_candidate(
        self,
        *,
        iteration: int,
        baseline_pass_rate: float,
        baseline_task_results: dict[str, str],
        baseline_exception_count: int = 0,
        reason: str,
        leaf_changes: Iterable[LeafChange] = (),
        changed_paths: Iterable[str] = (),
    ) -> CandidateRecord:
        """Persist a fail-closed quarantine result without a valid manifest."""
        leaf_ids = sorted({change.leaf_id for change in leaf_changes})
        payload = json.dumps(
            {
                "iteration": iteration,
                "reason": reason,
                "leaf_ids": leaf_ids,
                "changed_paths": sorted(changed_paths),
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
        candidate_id = f"actor-candidate-{iteration:03d}-invalid-{digest}"
        existing = self.state.candidates.get(candidate_id)
        if existing is not None:
            return existing
        record = CandidateRecord(
            candidate_id=candidate_id,
            source_iteration=iteration,
            baseline_iteration=iteration,
            baseline_pass_rate=baseline_pass_rate,
            baseline_task_results=dict(baseline_task_results),
            change_ids=["invalid-uncontrolled-change"],
            leaf_ids=leaf_ids,
            failure_patterns=["boundary_protocol_violation"],
            baseline_exception_count=max(0, int(baseline_exception_count)),
            status=CandidateStatus.QUARANTINE,
            rejection_reason=reason,
        )
        self.state.candidates[candidate_id] = record
        self.state.active_candidate_id = candidate_id
        self._transition(
            record,
            CandidateStatus.REJECTED,
            iteration=iteration,
            reason=reason,
        )
        self.save()
        return record

    def observe_evaluation(
        self,
        iteration: int,
        stats: dict[str, Any],
        diff: dict[str, Any] | None,
        *,
        allow_same_iteration: bool = False,
        allow_retention: bool = True,
    ) -> EvolutionDecision:
        if not self.policy.enabled:
            return EvolutionDecision(
                action="disabled",
                reason="Evolution stability control is disabled",
                target_confirmed=True,
            )

        self.bootstrap_champion(iteration, stats)
        active_id = self.state.active_candidate_id
        if not active_id:
            return EvolutionDecision(
                action="evolve",
                reason="Current workspace is the confirmed Champion",
                target_confirmed=True,
            )
        candidate = self.state.candidates.get(active_id)
        if candidate is None:
            self.state.active_candidate_id = None
            self.save()
            return EvolutionDecision(
                action="evolve",
                reason="Stale candidate reference cleared",
                target_confirmed=True,
            )

        if candidate.status == CandidateStatus.REJECTED:
            rollback = candidate.baseline_iteration if self.policy.auto_rollback else None
            return EvolutionDecision(
                action="rollback" if rollback is not None else "evolve",
                reason=candidate.rejection_reason or "Candidate rejected in quarantine",
                freeze_evolution=rollback is not None,
                rollback_iteration=rollback,
                target_confirmed=False,
                candidate_id=candidate.candidate_id,
            )
        if iteration < candidate.source_iteration or (
            iteration == candidate.source_iteration and not allow_same_iteration
        ):
            return EvolutionDecision(
                action="await_evaluation",
                reason="Candidate has not been evaluated yet",
                freeze_evolution=True,
                candidate_id=candidate.candidate_id,
            )

        pass_rate = float(stats.get("pass_rate", 0.0))
        global_delta = pass_rate - candidate.baseline_pass_rate
        exception_count = max(0, int(stats.get("n_exception", 0)))
        exception_delta = exception_count - candidate.baseline_exception_count
        harness_load_failure = bool(stats.get("harness_load_failure", False))
        harness_load_failure_reason = (
            str(stats["harness_load_failure_reason"])
            if stats.get("harness_load_failure_reason")
            else None
        )
        fixed: set[str] = set()
        cumulative = self.policy.acceptance_mode == "cumulative" and allow_retention
        if cumulative:
            validate_paired_stats(stats, candidate.baseline_task_results, expected_k=candidate.baseline_k)
        if candidate.baseline_task_results:
            current_results = stats.get("task_results", {}) or {}
            fixed = {
                task
                for task, baseline_result in candidate.baseline_task_results.items()
                if baseline_result == "fail" and current_results.get(task) == "pass"
            }
            regressed = {
                task
                for task, baseline_result in candidate.baseline_task_results.items()
                if baseline_result == "pass" and current_results.get(task) != "pass"
            }
        else:
            regressed = set((diff or {}).get("regressed", []) or [])

        total = len(candidate.baseline_task_results)
        # Budget exhaustion is a measured outcome, even when every task times
        # out. It does not establish that the harness failed to execute.
        timeout_exceptions = sum(
            stats.get("task_results", {}).get(task) == "exception"
            for task in set(stats.get("timeout_tasks", []) or [])
        )
        outage = (
            total > 0
            and exception_count - timeout_exceptions >= total > candidate.baseline_exception_count
        )
        if cumulative or harness_load_failure or outage:
            hard_failure = harness_load_failure or outage
            if harness_load_failure:
                reason = harness_load_failure_reason or "Candidate caused a Harness load failure"
            elif outage:
                reason = "Full-batch execution outage; restore the input harness"
            else:
                reason = (
                    "Retained runnable boundary-valid edit for cumulative evolution; "
                    f"paired delta {global_delta:+.4f} is boundary evidence, not a promotion gate"
                )
            candidate.observations.append(CandidateObservation(
                iteration=iteration, pass_rate=pass_rate, global_delta=global_delta,
                fixed_tasks=sorted(fixed), regressed_tasks=sorted(regressed),
                passed_gate=not hard_failure, reason=reason,
                exception_count=exception_count, exception_delta=exception_delta,
                harness_load_failure=harness_load_failure,
                harness_load_failure_reason=harness_load_failure_reason,
            ))
            if hard_failure:
                return self._reject(candidate, iteration, reason, force_rollback=True)
            return self._adopt(candidate, iteration, pass_rate, retained=True, reason=reason)

        effective_min_improvement = self.policy.min_global_improvement
        effective_min_fixed_tasks = self.policy.min_fixed_tasks
        threshold_note: str | None = None
        no_baseline_failures = False
        if candidate.baseline_task_results:
            comparable_total = len(candidate.baseline_task_results)
            baseline_failures = sum(
                result == "fail"
                for result in candidate.baseline_task_results.values()
            )
            if baseline_failures == 0 and (
                effective_min_improvement > 0 or effective_min_fixed_tasks > 0
            ):
                no_baseline_failures = True
            elif baseline_failures > 0:
                max_reachable_improvement = baseline_failures / comparable_total
                effective_min_improvement = min(
                    effective_min_improvement, max_reachable_improvement
                )
                effective_min_fixed_tasks = min(
                    effective_min_fixed_tasks, baseline_failures
                )
                if (
                    effective_min_improvement != self.policy.min_global_improvement
                    or effective_min_fixed_tasks != self.policy.min_fixed_tasks
                ):
                    threshold_note = (
                        "adaptive promotion thresholds: "
                        f"delta>={effective_min_improvement:+.4f}, "
                        f"fixed>={effective_min_fixed_tasks} "
                        f"({baseline_failures}/{comparable_total} baseline failures)"
                    )

        passed = True
        reasons: list[str] = []
        if no_baseline_failures:
            passed = False
            reasons.append(
                "probation baseline has no failed tasks available as promotion evidence"
            )
        if (
            self.policy.max_exception_increase is not None
            and exception_delta > self.policy.max_exception_increase
        ):
            passed = False
            reasons.append(
                f"exception count increased by {exception_delta}, exceeding budget "
                f"{self.policy.max_exception_increase}"
            )
        if global_delta < -self.policy.max_global_regression - _FLOAT_TOLERANCE:
            passed = False
            reasons.append(
                f"global pass@1 delta {global_delta:+.4f} exceeds regression budget"
            )
        if (
            self.policy.max_regressed_tasks is not None
            and len(regressed) > self.policy.max_regressed_tasks
        ):
            passed = False
            reasons.append(
                f"{len(regressed)} regressed tasks exceed budget "
                f"{self.policy.max_regressed_tasks}"
            )
        if global_delta + _FLOAT_TOLERANCE < effective_min_improvement:
            passed = False
            reasons.append(
                f"global delta {global_delta:+.4f} is below minimum "
                f"{effective_min_improvement:+.4f}"
            )
        if len(fixed) < effective_min_fixed_tasks:
            passed = False
            reasons.append(
                f"{len(fixed)} fixed tasks is below minimum "
                f"{effective_min_fixed_tasks}"
            )
        if threshold_note:
            reasons.append(threshold_note)
        if passed:
            reasons.append("candidate stayed inside all promotion guardrails")
        reason = "; ".join(reasons)
        candidate.observations.append(
            CandidateObservation(
                iteration=iteration,
                pass_rate=pass_rate,
                global_delta=global_delta,
                fixed_tasks=sorted(fixed),
                regressed_tasks=sorted(regressed),
                passed_gate=passed,
                reason=reason,
                exception_count=exception_count,
                exception_delta=exception_delta,
                harness_load_failure=harness_load_failure,
                harness_load_failure_reason=harness_load_failure_reason,
            )
        )

        if not passed:
            return self._reject(candidate, iteration, reason)

        candidate.probation_successes += 1
        if candidate.probation_successes < self.policy.probation_windows:
            self._transition(
                candidate,
                CandidateStatus.PROBATION,
                iteration=iteration,
                reason=(
                    f"Passed probation window {candidate.probation_successes}/"
                    f"{self.policy.probation_windows}"
                ),
            )
            self.save()
            probation_reason = (
                f"Candidate passed {candidate.probation_successes}/"
                f"{self.policy.probation_windows} validation windows"
            )
            if threshold_note:
                probation_reason += f"; {threshold_note}"
            return EvolutionDecision(
                action="probation",
                reason=probation_reason,
                freeze_evolution=True,
                target_confirmed=False,
                candidate_id=candidate.candidate_id,
            )

        return self._adopt(
            candidate, iteration, pass_rate, retained=False,
            reason="Candidate promoted to Champion" + (f"; {threshold_note}" if threshold_note else ""),
        )

    def invalidate_evaluation(self, iteration: int, reason: str) -> EvolutionDecision:
        """Abort an unmeasured candidate without labelling its leaves harmful."""
        candidate = self.state.candidates[self.state.active_candidate_id]
        candidate.evaluation_error = reason
        return self._reject(candidate, iteration, reason, force_rollback=True)

    def _reject(
        self, candidate: CandidateRecord, iteration: int, reason: str, *,
        force_rollback: bool = False,
    ) -> EvolutionDecision:
        candidate.rejection_reason = reason
        self._transition(candidate, CandidateStatus.REJECTED, iteration=iteration, reason=reason)
        rollback = candidate.baseline_iteration if force_rollback or self.policy.auto_rollback else None
        self.save()
        return EvolutionDecision(
            action="rollback" if rollback is not None else "evolve", reason=reason,
            freeze_evolution=rollback is not None, rollback_iteration=rollback,
            target_confirmed=False, candidate_id=candidate.candidate_id,
        )

    def _adopt(
        self, candidate: CandidateRecord, iteration: int, pass_rate: float, *,
        retained: bool, reason: str,
    ) -> EvolutionDecision:
        # The persisted champion_* fields identify the current working harness.
        # RETAINED explicitly distinguishes exploration from a gated promotion.
        previous_champion_id = self.state.champion_candidate_id
        if (
            previous_champion_id is not None
            and previous_champion_id != candidate.candidate_id
        ):
            previous = self.state.candidates.get(previous_champion_id)
            if previous is not None and previous.status in INCUMBENT_STATUSES:
                self._transition(
                    previous,
                    CandidateStatus.RETIRED,
                    iteration=iteration,
                    reason=f"Superseded by {candidate.candidate_id}",
                )
        self._transition(
            candidate,
            CandidateStatus.RETAINED if retained else CandidateStatus.CHAMPION,
            iteration=iteration,
            reason=reason,
        )
        self.state.champion_iteration = iteration
        self.state.champion_pass_rate = pass_rate
        self.state.champion_candidate_id = candidate.candidate_id
        self.state.active_candidate_id = None
        self.save()
        return EvolutionDecision(
            action="retain" if retained else "promote",
            reason=reason,
            freeze_evolution=True,
            target_confirmed=not retained,
            candidate_id=candidate.candidate_id,
        )

    def mark_rolled_back(self, candidate_id: str, iteration: int) -> None:
        candidate = self.state.candidates.get(candidate_id)
        if candidate is None:
            return
        self._transition(
            candidate,
            CandidateStatus.ROLLED_BACK,
            iteration=iteration,
            reason="Workspace restored to the candidate baseline Champion",
        )
        self.state.active_candidate_id = None
        self.save()
