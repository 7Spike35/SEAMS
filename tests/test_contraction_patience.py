"""Contraction requires repeated measured failures, not elapsed iterations."""

import json

import pytest

from evolution_strategies.dynamic_boundary import DynamicBoundaryController, DynamicBoundaryPolicy
from evolution_strategies.leaves import build_fixed_leaf_schema
from evolution_strategies.stability import CandidateStatus
from test_cumulative_evolution import config
from test_dynamic_boundary import candidate, write_harness


TARGET = "long_term_memory.playbook"


def setup_boundary(tmp_path):
    workspace = tmp_path / "workspace"
    write_harness(workspace)
    cfg = config()
    cfg["evolution_control"]["dynamic_boundary"]["update_interval_stream_batches"] = 1
    boundary = DynamicBoundaryController(cfg, tmp_path)
    leaves = build_fixed_leaf_schema(workspace)
    boundary.initialize_or_reconcile(leaves, iteration=1)
    boundary.admit_agent_expansion_leaves(
        iteration=1, leaf_ids=[TARGET], reason="test mechanism",
        leaves=leaves, evaluation_role="stream",
    )
    return cfg, boundary, leaves


def observe(boundary, leaves, iteration, delta, *, fingerprint=None):
    boundary.prepare_stream_batch(iteration=iteration, leaves=leaves)
    cid = f"edit-{iteration}"
    boundary.register_candidate(cid, [TARGET], CandidateStatus.CHALLENGER,
                                fingerprint=fingerprint or cid)
    record = candidate(cid, TARGET, status=CandidateStatus.RETAINED, delta=delta)
    boundary.sync_candidate_outcomes({cid: record})
    boundary.sync_candidate_outcomes({cid: record})
    return boundary.finalize_stream_batch(iteration=iteration, leaves=leaves)


@pytest.mark.parametrize("deltas", [[], [0], [-.05], [-.05, -.05], [-.05, 0, -.05, 0, 0]])
def test_untried_tied_and_sparse_negative_leaves_do_not_expire(tmp_path, deltas):
    _, boundary, leaves = setup_boundary(tmp_path)
    for iteration, delta in enumerate(deltas, 1):
        observe(boundary, leaves, iteration, delta)
    for iteration in range(len(deltas) + 1, 31):
        boundary.finalize_stream_batch(iteration=iteration, leaves=leaves)
    assert TARGET in boundary.editable_leaf_ids
    assert "system_rule.frozen" in boundary.editable_leaf_ids
    assert boundary.state["evidence"][TARGET]["inactivity_penalty"] == 0


def test_repeated_negative_edits_contract_with_auditable_evidence_and_can_reenter(tmp_path):
    _, boundary, leaves = setup_boundary(tmp_path)
    for iteration in (1, 2):
        observe(boundary, leaves, iteration, -.05)
        assert TARGET in boundary.editable_leaf_ids
    observe(boundary, leaves, 3, -.05)
    assert TARGET not in boundary.editable_leaf_ids
    history = next(h for h in reversed(boundary.state["history"]) if h["event"] == "boundary_updated")
    evidence = next(iter(history["contraction_evidence"].values()))[TARGET]
    assert evidence["negative_trials"] == 3
    assert evidence["candidate_ids"] == ["edit-1", "edit-2", "edit-3"]
    assert TARGET not in boundary.state["permanently_locked_leaf_ids"]
    for iteration in (4, 5):
        boundary.finalize_stream_batch(iteration=iteration, leaves=leaves)
    boundary.admit_agent_expansion_leaves(
        iteration=5, leaf_ids=[TARGET], reason="repair the mechanism", leaves=leaves,
        evaluation_role="stream",
    )
    assert TARGET in boundary.editable_leaf_ids
    assert boundary.state["evidence"][TARGET]["paired_trials"] == []
    observe(boundary, leaves, 6, -.05)
    assert TARGET in boundary.editable_leaf_ids


def test_positive_recovery_and_recent_window_override_old_lifetime_score(tmp_path):
    _, boundary, leaves = setup_boundary(tmp_path)
    # Two failures followed by recovery: old failures eventually leave the window.
    for iteration, delta in enumerate([-.05, -.05, .05, .05, .05, .05, .05], 1):
        observe(boundary, leaves, iteration, delta)
        assert TARGET in boundary.editable_leaf_ids
    window = boundary._contraction_evidence(boundary.state["evidence"][TARGET])
    assert window["negative_trials"] == 0
    assert window["candidate_ids"] == [f"edit-{i}" for i in range(3, 8)]
    # Three negative trials with two recent positives still lack net evidence.
    for iteration in (8, 9, 10):
        observe(boundary, leaves, iteration, -.05)
        assert TARGET in boundary.editable_leaf_ids
    observe(boundary, leaves, 11, -.05)
    assert TARGET not in boundary.editable_leaf_ids


def test_same_candidate_reruns_are_not_new_trials_even_after_reload(tmp_path):
    cfg, boundary, leaves = setup_boundary(tmp_path)
    for iteration in range(1, 5):
        observe(boundary, leaves, iteration, -.05, fingerprint="same-content")
        boundary = DynamicBoundaryController(cfg, tmp_path)
        assert TARGET in boundary.editable_leaf_ids
        assert len(boundary.state["evidence"][TARGET]["paired_trials"]) == 1
    observe(boundary, leaves, 5, -.05)
    assert TARGET in boundary.editable_leaf_ids
    observe(boundary, leaves, 6, -.05)
    assert TARGET not in boundary.editable_leaf_ids


def test_other_leaf_changes_cannot_multiply_one_leaf_edit_vote(tmp_path):
    _, boundary, leaves = setup_boundary(tmp_path)
    for iteration in (1, 2, 3):
        cid = f"combination-{iteration}"
        boundary.register_candidate(
            cid, [TARGET, "system_rule.frozen"], CandidateStatus.CHALLENGER,
            fingerprint=cid,
            leaf_fingerprints={TARGET: "same-leaf-edit", "system_rule.frozen": cid},
        )
        record = candidate(cid, TARGET, status=CandidateStatus.RETAINED, delta=-.05)
        boundary.sync_candidate_outcomes({cid: record})
        boundary.finalize_stream_batch(iteration=iteration, leaves=leaves)
    assert TARGET in boundary.editable_leaf_ids
    trials = boundary.state["evidence"][TARGET]["paired_trials"]
    assert len(trials) == 1
    assert trials[0]["coedited_leaf_ids"] == sorted([TARGET, "system_rule.frozen"])
    assert "system_rule.frozen" not in boundary.editable_leaf_ids


def test_repeat_observation_refreshes_a_vote_without_preserving_stale_failure(tmp_path):
    _, boundary, leaves = setup_boundary(tmp_path)
    observe(boundary, leaves, 1, -.05, fingerprint="same-edit")
    observe(boundary, leaves, 2, .05, fingerprint="same-edit")
    summary = boundary._contraction_evidence(boundary.state["evidence"][TARGET])
    assert summary["trial_count"] == 1
    assert summary["score"] == 1
    assert summary["negative_trials"] == 0


def test_legacy_negative_totals_cannot_fabricate_recent_trials(tmp_path):
    cfg, boundary, leaves = setup_boundary(tmp_path)
    boundary.state["evidence"][TARGET].update(
        score=-100, validated_outcome_score=-100, failed_uses=100,
    )
    del boundary.state["evidence"][TARGET]["paired_trials"]
    boundary.path.write_text(json.dumps(boundary.state))
    boundary = DynamicBoundaryController(cfg, tmp_path)
    boundary.finalize_stream_batch(iteration=1, leaves=leaves)
    assert TARGET in boundary.editable_leaf_ids
    assert boundary._contraction_evidence(boundary.state["evidence"][TARGET])["trial_count"] == 0


def test_dependency_unit_waits_for_repeated_evidence_then_contracts_together(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "code_agent.yaml").write_text("type: nexau\ntools: []\n")
    leaves = build_fixed_leaf_schema(workspace)
    cfg = config()
    cfg["evolution_control"]["dynamic_boundary"].update(
        update_interval_stream_batches=1, max_contract_per_update=1,
        seed={"leaf_ids": ["create:tool_implementations"]},
    )
    boundary = DynamicBoundaryController(cfg, tmp_path)
    boundary.initialize_or_reconcile(leaves, iteration=1)
    members = {"create:tool_implementations", "create:tool_descriptions",
               "system_rules:code_agent.yaml#$.tools"}
    assert members <= boundary.editable_leaf_ids
    for iteration in (1, 2, 3):
        cid = f"unit-edit-{iteration}"
        boundary.register_candidate(cid, members, CandidateStatus.CHALLENGER, fingerprint=cid)
        record = candidate(cid, "create:tool_implementations", status=CandidateStatus.RETAINED, delta=-.05)
        record.leaf_ids = sorted(members)
        boundary.sync_candidate_outcomes({cid: record})
        boundary.finalize_stream_batch(iteration=iteration, leaves=leaves)
        if iteration < 3:
            assert members <= boundary.editable_leaf_ids
    assert not members & boundary.editable_leaf_ids
    history = boundary.state["history"][-1]
    assert set(history["contracted_leaf_ids"]) == members
    assert len(history["contracted_probe_unit_ids"]) == 1


@pytest.mark.parametrize("window,failures", [(0, 1), (2, 3), (5, 0)])
def test_invalid_patience_configuration_is_rejected(window, failures):
    cfg = config()
    cfg["evolution_control"]["dynamic_boundary"].update(
        contraction_window=window, contraction_min_failures=failures,
    )
    with pytest.raises(ValueError, match="contraction_"):
        DynamicBoundaryPolicy.from_config(cfg)
