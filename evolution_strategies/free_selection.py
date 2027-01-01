"""Visit reservation, aggregation and validation for free-diff initial selection."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable


RETIRED_CHANGE_REJECTION_PREFIX = (
    "Free-selection eligibility rejected a change set"
)


def soft_frontier_leaf_ids(
    evolvable_leaf_ids: Iterable[str],
    *,
    visited_leaf_ids: Iterable[str] = (),
    blocked_leaf_ids: Iterable[str] = (),
    seed: str,
    frontier_size: int,
    worker_index: int = 0,
) -> list[str]:
    """Return a deterministic recommendation, never a permission boundary."""
    visited = {str(item) for item in visited_leaf_ids}
    blocked = {str(item) for item in blocked_leaf_ids}
    unexplored = {
        str(item)
        for item in evolvable_leaf_ids
        if str(item) not in visited and str(item) not in blocked
    }
    ordered = sorted(
        unexplored,
        key=lambda leaf_id: (
            hashlib.sha256(f"{seed}:{leaf_id}".encode("utf-8")).hexdigest(),
            leaf_id,
        ),
    )
    size = max(1, int(frontier_size))
    if worker_index and ordered:
        # Spread suggestions across a wave without partitioning write access.
        start = worker_index * size % len(ordered)
        ordered = ordered[start:] + ordered[:start]
    return ordered[:size]


def reserve_probe_visits(
    ledger: Path, leaf_ids: Iterable[str], *, visit_cap: int
) -> list[str]:
    """Claim an entire candidate's visits before paired validation, or none.

    Workers share only this small per-wave ledger. The lock must never span a
    model call. The next wave starts from actual outcomes, not reservations.
    """
    import fcntl

    changed = set(leaf_ids)
    with ledger.open("r+", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        counts = json.load(stream)
        conflicts = sorted(k for k in changed if counts.get(k, 0) >= visit_cap)
        if conflicts:
            return conflicts
        for key in changed:
            counts[key] = counts.get(key, 0) + 1
        stream.seek(0)
        json.dump(counts, stream, sort_keys=True)
        stream.truncate()
    return []


def summarize_free_selection(
    worker_records: list[dict[str, Any]],
    *,
    prequalified_leaf_ids: Iterable[str] = (),
) -> tuple[list[str], list[str], dict[str, dict[str, Any]]]:
    """Aggregate nonnegative groups and hard locks from isolated workers."""
    qualified = {str(item) for item in prequalified_leaf_ids}
    permanently_locked: set[str] = set()
    outcomes: dict[str, dict[str, Any]] = {}
    for record in worker_records:
        pre_iteration = int(record["pre_iteration"])
        outcome = dict(record["outcome"])
        outcomes[f"pre_iteration_{pre_iteration:03d}"] = outcome
        changed = {
            str(item) for item in outcome.get("changed_leaf_ids", []) or []
        }
        if outcome.get("outcome") in {"positive", "neutral"}:
            qualified.update(changed)
        elif outcome.get("outcome") == "hard_error":
            permanently_locked.update(changed)
    qualified.difference_update(permanently_locked)
    return sorted(qualified), sorted(permanently_locked), outcomes


def free_selection_progress(
    worker_records: list[dict[str, Any]],
    *,
    max_modifications_per_leaf: int,
    preselected_retired_leaf_ids: Iterable[str] = (),
    count_all_validated_outcomes: bool = True,
) -> dict[str, Any]:
    """Derive visits and next-worker eligibility from completed outcomes."""
    preselected_retired = {
        str(item) for item in preselected_retired_leaf_ids
    }
    # A carried-forward qualified leaf has already exhausted its selection
    # budget. It remains part of B0, but is unavailable to every new
    # discovery worker from the first pre-iteration onward.
    visit_counts: Counter[str] = Counter(
        {
            leaf_id: max_modifications_per_leaf
            for leaf_id in preselected_retired
        }
    )
    visited: set[str] = set(preselected_retired)
    permanently_locked: set[str] = set()
    counted_categories = (
        {"positive", "negative", "neutral", "hard_error"}
        if count_all_validated_outcomes
        else {"positive", "negative"}
    )
    for record in worker_records:
        outcome = record.get("outcome", {}) or {}
        changed = {
            str(item) for item in outcome.get("changed_leaf_ids", []) or []
        }
        category = str(outcome.get("outcome", ""))
        if category == "retired_region_rejected":
            continue
        if category in {"positive", "negative", "neutral", "hard_error"}:
            visited.update(changed)
        # Every mapped candidate that reached a final paired outcome consumes
        # one visit. Neutral outcomes are real experiments too; excluding them
        # allowed a repeatedly edited leaf to remain exposed indefinitely.
        if category in counted_categories:
            visit_counts.update(changed)
        if category == "hard_error":
            permanently_locked.update(changed)
    visit_capped = {
        leaf_id
        for leaf_id, count in visit_counts.items()
        if count >= max_modifications_per_leaf
    }
    return {
        "visited_leaf_ids": sorted(visited),
        "visit_counts": dict(sorted(visit_counts.items())),
        "visit_capped_leaf_ids": sorted(visit_capped),
        "permanently_locked_leaf_ids": sorted(permanently_locked),
        "blocked_leaf_ids": sorted(permanently_locked | visit_capped),
    }


def _outcome_records(
    outcomes: dict[str, dict[str, Any]], completed: int
) -> list[dict[str, Any]]:
    return [
        {
            "pre_iteration": iteration,
            "outcome": outcomes[f"pre_iteration_{iteration:03d}"],
        }
        for iteration in range(1, completed + 1)
    ]


def validate_free_selection_artifact(payload: dict[str, Any]) -> None:
    """Fail closed on incomplete attribution, coverage, or launch eligibility."""
    selection = payload.get("selection", {}) or {}
    coverage = payload.get("coverage", {}) or {}
    criteria = selection.get("criteria", {}) or {}
    schema_version = int(payload.get("schema_version", 0) or 0)
    include_neutral = schema_version >= 5
    bounded_discovery = schema_version >= 6
    visit_cap = 2 if include_neutral else 3
    required_criteria = {
        "selection_strategy": "free_diff_attribution",
        "attribution_method": "post_hoc_atomic_diff",
        "paired_global_delta": ">= 0" if include_neutral else "> 0",
        "probe_harness_retained": False,
        "max_modifications_per_leaf": visit_cap,
    }
    if include_neutral:
        required_criteria["validated_outcomes_visit_cap"] = True
    if bounded_discovery:
        required_criteria.update(full_leaf_coverage_required=False, uncovered_leaf_policy="frozen")
    for key, expected in required_criteria.items():
        if criteria.get(key) != expected:
            raise RuntimeError(
                f"Free-selection artifact has invalid criterion {key!r}"
            )

    requested = int(criteria.get("pre_iterations", 0))
    completed = int(coverage.get("pre_iterations_completed", -1))
    early_terminated = bool(coverage.get("early_terminated", False))
    if requested < 1 or completed < 1 or completed > requested:
        raise RuntimeError("Free-selection artifact has invalid pre-iteration coverage")
    if completed < requested and not early_terminated:
        raise RuntimeError("Free-selection artifact has incomplete pre-iterations")
    if early_terminated and (
        coverage.get("early_termination_reason") != "all_leaves_visited"
        or coverage.get("untouched_leaf_ids")
    ):
        raise RuntimeError("Free-selection artifact has invalid early termination")
    if coverage.get("untested_pre_iteration_ids"):
        raise RuntimeError("Free-selection artifact has untested pre-iterations")
    full_coverage_required = bool(
        criteria.get("full_leaf_coverage_required", schema_version >= 4)
    )
    structured_coverage = full_coverage_required or bounded_discovery
    if structured_coverage:
        if criteria.get("frontier_is_write_boundary") is not False:
            raise RuntimeError(
                "Free-selection artifact must declare its frontier as soft guidance"
            )
        if full_coverage_required and coverage.get("untouched_leaf_ids"):
            raise RuntimeError(
                "Free-selection artifact cannot form B0 before every leaf has "
                "actual modification evidence"
            )
        universe = {
            str(item) for item in coverage.get("leaf_universe_ids", []) or []
        }
        if not universe or len(universe) != int(
            coverage.get("leaf_universe_count", -1)
        ):
            raise RuntimeError(
                "Free-selection artifact has an incomplete leaf universe ledger"
            )

    outcomes = selection.get("pre_iteration_outcomes", {}) or {}
    expected_ids = {
        f"pre_iteration_{iteration:03d}"
        for iteration in range(1, completed + 1)
    }
    if set(outcomes) != expected_ids:
        raise RuntimeError(
            "Free-selection outcomes do not match completed pre-iterations"
        )
    fingerprints = {
        str(outcome.get("h0_fingerprint"))
        for outcome in outcomes.values()
        if outcome.get("h0_fingerprint")
    }
    if len(fingerprints) != 1:
        raise RuntimeError("Free-selection workers did not share one immutable H0")

    progress_records = _outcome_records(outcomes, completed)
    preselected_retired = {
        str(item)
        for item in criteria.get("preselected_retired_leaf_ids", []) or []
    }
    if structured_coverage and preselected_retired:
        raise RuntimeError(
            "Full-coverage free selection cannot count preselected leaves as "
            "actual modification evidence"
        )
    count_all_validated_outcomes = bool(
        criteria.get("validated_outcomes_visit_cap", False)
    )
    progress = free_selection_progress(
        progress_records,
        max_modifications_per_leaf=visit_cap,
        preselected_retired_leaf_ids=preselected_retired,
        count_all_validated_outcomes=count_all_validated_outcomes,
    )
    if full_coverage_required and set(progress["visited_leaf_ids"]) != universe:
        raise RuntimeError(
            "Free-selection artifact cannot form B0 without actual outcomes "
            "covering the complete leaf universe"
        )
    if bounded_discovery:
        visited = set(progress["visited_leaf_ids"])
        if criteria.get("reserve_visits_before_validation") and any(
            count > visit_cap for count in progress["visit_counts"].values()
        ):
            raise RuntimeError("Free-selection artifact exceeds the per-leaf visit cap")
        untouched = set(coverage.get("untouched_leaf_ids", []))
        if not visited <= universe or untouched != universe - visited:
            raise RuntimeError("Bounded selection has inconsistent untouched atom coverage")
        if untouched and (completed != requested or early_terminated):
            raise RuntimeError("Uncovered atoms can remain frozen only at the probe cap")
    coverage_checks = {
        "selection_visit_counts": progress["visit_counts"],
        "touched_leaf_ids": progress["visited_leaf_ids"],
        "visit_capped_leaf_ids": progress["visit_capped_leaf_ids"],
    }
    for key, expected in coverage_checks.items():
        actual = coverage.get(key)
        if key.endswith("_leaf_ids"):
            matches = set(actual or []) == set(expected)
        else:
            matches = actual == expected
        if not matches:
            raise RuntimeError(
                f"Free-selection artifact has inconsistent coverage field {key!r}"
            )

    worker_concurrency = int(
        criteria.get(
            "worker_concurrency",
            criteria.get("parallel_pre_iterations", 0),
        )
    )
    execution_mode = criteria.get("execution_mode")
    if execution_mode not in {None, "serial", "parallel"}:
        raise RuntimeError("Free-selection artifact has invalid execution mode")
    if execution_mode == "serial" and worker_concurrency != 1:
        raise RuntimeError(
            "Serial free-selection artifact must use one worker at a time"
        )
    workers = sorted(
        payload.get("workers", []) or [],
        key=lambda item: int(item.get("pre_iteration", 0)),
    )
    if worker_concurrency < 1 or len(workers) != completed:
        raise RuntimeError("Free-selection artifact worker ledger is incomplete")
    prior_records: list[dict[str, Any]] = []
    seed = str(criteria.get("random_seed", "0"))
    frontier_size = max(1, int(criteria.get("soft_frontier_size", 3)))
    universe = {
        str(item) for item in coverage.get("leaf_universe_ids", []) or []
    }
    for wave_start in range(0, completed, worker_concurrency):
        prior_progress = free_selection_progress(
            prior_records,
            max_modifications_per_leaf=visit_cap,
            preselected_retired_leaf_ids=preselected_retired,
            count_all_validated_outcomes=count_all_validated_outcomes,
        )
        expected_blocked = set(prior_progress["blocked_leaf_ids"])
        wave = workers[wave_start : wave_start + worker_concurrency]
        expected_ordinals = list(
            range(wave_start + 1, wave_start + len(wave) + 1)
        )
        if [int(item.get("pre_iteration", 0)) for item in wave] != expected_ordinals:
            raise RuntimeError("Free-selection artifact workers are not contiguous")
        for index, worker in enumerate(wave):
            if set(worker.get("blocked_leaf_ids_at_launch", []) or []) != expected_blocked:
                raise RuntimeError(
                    "Free-selection worker did not enforce prior-completion eligibility"
                )
            if structured_coverage:
                expected_frontier = soft_frontier_leaf_ids(
                    universe,
                    visited_leaf_ids=prior_progress["visited_leaf_ids"],
                    blocked_leaf_ids=expected_blocked,
                    seed=seed,
                    frontier_size=frontier_size,
                    worker_index=index if criteria.get("spread_soft_frontier") else 0,
                )
                if set(worker.get("editable_leaf_ids_at_launch", []) or []) != (
                    universe - expected_blocked
                ):
                    raise RuntimeError(
                        "Free-selection worker did not expose the complete eligible "
                        "leaf universe"
                    )
                if list(worker.get("soft_frontier_leaf_ids_at_launch", []) or []) != (
                    expected_frontier
                ):
                    raise RuntimeError(
                        "Free-selection worker soft frontier is not reproducible"
                    )
            ordinal = int(worker["pre_iteration"])
            prior_records.append(
                {
                    "pre_iteration": ordinal,
                    "outcome": outcomes[f"pre_iteration_{ordinal:03d}"],
                }
            )

    qualified: set[str] = set(preselected_retired)
    permanently_locked: set[str] = set()
    for pre_iteration_id, outcome in outcomes.items():
        changed = {
            str(item) for item in outcome.get("changed_leaf_ids", []) or []
        }
        category = outcome.get("outcome")
        if category == "positive" or (include_neutral and category == "neutral"):
            try:
                delta = float(outcome.get("global_delta"))
            except (TypeError, ValueError):
                delta = float("nan")
            valid_delta = math.isfinite(delta) and (
                delta > 0 if category == "positive" else delta == 0
            )
            # A neutral probe may have been rolled back by the candidate's
            # improvement gate. B0 admission is independent of retaining that
            # probe Harness: all probe edits are discarded before formal runs.
            valid_status = outcome.get("candidate_status") in (
                {"champion"} if category == "positive"
                else {"champion", "rolled_back"}
            )
            hard_error = any(outcome.get(key, False) for key in (
                "candidate_crashed", "harness_load_failure", "invalid_modification",
            ))
            if not valid_status or not valid_delta or not changed or hard_error:
                raise RuntimeError(
                    f"Free-selection artifact has an invalid {category} outcome: "
                    f"{pre_iteration_id}"
                )
            qualified.update(changed)
        elif outcome.get("outcome") == "hard_error":
            permanently_locked.update(changed)
    qualified.difference_update(permanently_locked)

    recorded_qualified = {
        str(item) for item in selection.get("qualified_leaf_ids", []) or []
    }
    recorded_locked = {
        str(item)
        for item in selection.get("permanently_locked_leaf_ids", []) or []
    }
    if recorded_qualified != qualified or recorded_locked != permanently_locked:
        raise RuntimeError(
            "Free-selection artifact B0/locks do not match attributed outcomes"
        )
    if bounded_discovery and set(selection.get("excluded_leaf_ids", [])) != universe - qualified:
        raise RuntimeError("Bounded selection has inconsistent frozen atom ledger")
    if not qualified and not bounded_discovery:
        raise RuntimeError(
            "Selected initial-boundary selection failure: no qualifying candidate"
        )
