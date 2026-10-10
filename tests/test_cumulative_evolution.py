"""Cumulative boundary evolution: lifecycle, evidence, rollback, and protocol."""

from pathlib import Path
import shutil

import pytest
import yaml

import evolve
from evolution_strategies import AtomicEvolutionRuntime, PeriodicFullEvaluationPolicy
from evolution_strategies.periodic_evaluation import select_smoothed_checkpoint
from evolution_strategies.runtime import rollback_atomic_metadata
from evolution_strategies.stability import CandidateStatus, EvolutionController, StabilityPolicy
from test_dynamic_boundary import boundary_config, candidate, write_harness


ROOT = Path(__file__).resolve().parents[1]
# Explicit legacy policy fixture; release defaults are tested separately.
PROFILE = {'evolution_control': {'stability': {'acceptance_mode': 'cumulative',
                                     'probation_windows': 1,
                                     'max_leaf_changes': None,
                                     'max_independent_hypotheses': None,
                                     'auto_rollback': True},
                       'dynamic_boundary': {'contraction_window': 5,
                                            'contraction_min_failures': 3,
                                            'contract_score_threshold': -1,
                                            'inactivity_penalty_updates': None,
                                            'max_probation_updates': None},
                       'periodic_full_evaluation': {'checkpoint_selection': 'latest'}}}


def config():
    base = boundary_config(seed={
        "leaf_ids": ["system_rule.frozen", "tool.run.description"],
        "include_long_term_memory": False,
        "include_memory_policies": False,
        "include_conservative_tool_guidance": False,
    })
    base["experiment"] = {"same_iteration_validation": True}
    return evolve.deep_merge(base, PROFILE)


def stats(passes, exceptions=0):
    return {
        "pass_rate": passes / 20,
        "n_pass": passes, "n_fail": 20 - passes - exceptions,
        "n_exception": exceptions, "n_total": 20,
        "task_results": {
            f"task-{i}": "pass" if i < passes else "exception" if i >= 20 - exceptions else "fail"
            for i in range(20)
        },
    }


def register(controller, iteration, baseline):
    return controller.register_candidate(
        {"iteration": iteration, "changes": [{"id": f"change-{iteration}", "target_leaf_ids": ["leaf"]}]},
        baseline_iteration=iteration, baseline_pass_rate=baseline["pass_rate"],
        baseline_task_results=baseline["task_results"], baseline_exception_count=baseline["n_exception"],
    )


@pytest.mark.parametrize("before,after,exceptions", [(13,12,4), (17,13,1), (11,7,2), (14,15,0), (10,10,0)])
def test_valid_paired_changes_retain_without_claiming_improvement(tmp_path, before, after, exceptions):
    # Synthetic paired outcomes exercise declines, gains, exceptions and ties.
    controller = EvolutionController(tmp_path, StabilityPolicy.from_config(config()))
    record = register(controller, 1, stats(before))
    decision = controller.observe_evaluation(1, stats(after, exceptions), None, allow_same_iteration=True)
    assert decision.action == "retain"
    assert record.status == CandidateStatus.RETAINED
    assert not decision.target_confirmed
    assert controller.state.active_candidate_id is None
    assert record.observations[-1].global_delta == pytest.approx((after-before)/20)


def test_retained_workspace_survives_resume_and_is_next_edits_parent(tmp_path):
    workspace = tmp_path / "workspace"
    write_harness(workspace)
    for iteration, (before, after) in enumerate([(13,12), (12,13)], 1):
        snapshot = tmp_path / "runs" / f"iteration_{iteration:03d}" / "input" / "workspace"
        shutil.copytree(workspace, snapshot)
        if iteration == 2:
            assert "improvement-1" in (snapshot / "systemprompt.md").read_text()
        runtime = AtomicEvolutionRuntime(config(), tmp_path)
        leaves = runtime.index_snapshot(snapshot.parent, snapshot, iteration=iteration)
        body = (workspace / "systemprompt.md").read_text().replace(
            "<!-- /che-leaf -->", f"improvement-{iteration}\n<!-- /che-leaf -->"
        )
        (workspace / "systemprompt.md").write_text(body)
        registration = runtime.register_produced_candidate(
            iteration=iteration, stats=stats(before), baseline_stats=stats(before),
            snapshot_dir=snapshot, workspace_dir=workspace,
        )
        assert registration.status == "challenger"
        decision = runtime.observe(iteration, stats(after), None, paired_boundary_evidence=True, allow_same_iteration=True)
        assert evolve.apply_early_stability_decision(runtime, iteration=iteration, workspace_dir=workspace, decision=decision) is None
        runtime.finalize_boundary_batch(iteration=iteration, leaves=leaves, selected_leaf_ids=registration.leaf_ids, evaluation_role="stream")
        evidence = runtime.dynamic_boundary.state["evidence"]["system_rule.frozen"]
        assert evidence["validated_outcome_score"] == (-1 if iteration == 1 else 0)
        assert "system_rule.frozen" in runtime.dynamic_boundary.editable_leaf_ids
        checkpoint = evolve.record_champion_checkpoint(
            exp_dir=tmp_path, workspace_dir=workspace, iteration=iteration,
            pass_rate=stats(after)["pass_rate"], evaluation_role="stream",
            champion_iteration=iteration, policy=PeriodicFullEvaluationPolicy.from_config(config()),
        )
        assert checkpoint["pass_rate"] == after/20
    assert sorted(c.status for c in runtime.controller.state.candidates.values()) == ["retained", "retired"]
    rollback_atomic_metadata(tmp_path, 2)
    resumed = AtomicEvolutionRuntime(config(), tmp_path)
    assert resumed.controller.state.champion_iteration == 1
    assert list(resumed.controller.state.candidates.values())[0].status == CandidateStatus.RETAINED


@pytest.mark.parametrize("load_failure", [False, True])
def test_execution_failure_rolls_back_to_input_and_keeps_candidate_audit(tmp_path, load_failure):
    workspace = tmp_path / "workspace"
    write_harness(workspace)
    snapshot = tmp_path / "runs/iteration_001/input/workspace"
    shutil.copytree(workspace, snapshot)
    runtime = AtomicEvolutionRuntime(config(), tmp_path)
    runtime.index_snapshot(snapshot.parent, snapshot, iteration=1)
    (workspace / "systemprompt.md").write_text((workspace / "systemprompt.md").read_text().replace("Verify", "BROKEN Verify"))
    registration = runtime.register_produced_candidate(iteration=1, stats=stats(13), snapshot_dir=snapshot, workspace_dir=workspace)
    result = stats(0, 20) if not load_failure else {**stats(12, 1), "harness_load_failure": True}
    decision = runtime.observe(1, result, None, paired_boundary_evidence=True, allow_same_iteration=True)
    assert decision.action == "rollback"
    evolve.apply_early_stability_decision(runtime, iteration=1, workspace_dir=workspace, decision=decision)
    assert (workspace / "systemprompt.md").read_text() == (snapshot / "systemprompt.md").read_text()
    assert runtime.controller.state.candidates[registration.candidate_id].status == CandidateStatus.ROLLED_BACK
    assert "system_rule.frozen" not in runtime.dynamic_boundary.editable_leaf_ids
    assert runtime.dynamic_boundary.state["permanently_locked_leaf_ids"] == []


def test_cumulative_mode_does_not_admit_out_of_boundary_edit(tmp_path):
    workspace = tmp_path / "workspace"
    write_harness(workspace)
    snapshot = tmp_path / "runs/iteration_001/input/workspace"
    shutil.copytree(workspace, snapshot)
    runtime = AtomicEvolutionRuntime(config(), tmp_path)
    runtime.index_snapshot(snapshot.parent, snapshot, iteration=1)
    (workspace / "LongTermMEMORY.md").write_text("Outside B_t\n")
    registration = runtime.register_produced_candidate(iteration=1, stats=stats(13), snapshot_dir=snapshot, workspace_dir=workspace)
    assert registration.restored
    assert (workspace / "LongTermMEMORY.md").read_text() == (snapshot / "LongTermMEMORY.md").read_text()


def test_multiple_hypotheses_and_many_leaves_are_admitted(tmp_path):
    controller = EvolutionController(tmp_path, StabilityPolicy.from_config(config()))
    record = controller.register_candidate(
        {"iteration": 1, "changes": [{"id": str(i), "target_leaf_ids": [f"leaf-{i}"]} for i in range(8)]},
        baseline_iteration=1, baseline_pass_rate=0.5,
    )
    assert record.status == CandidateStatus.CHALLENGER
    assert len(record.leaf_ids) == 8


def test_tie_and_soft_decline_do_not_immediately_expire_new_boundary(tmp_path):
    workspace = tmp_path / "workspace"
    write_harness(workspace)
    runtime = AtomicEvolutionRuntime(config(), tmp_path)
    (tmp_path / "input").mkdir()
    leaves = runtime.index_snapshot(tmp_path / "input", workspace, iteration=1)
    boundary = runtime.dynamic_boundary
    target = "long_term_memory.playbook"
    boundary.admit_agent_expansion_leaves(iteration=1, leaf_ids=[target], reason="new mechanism", leaves=leaves, evaluation_role="stream")
    for i, delta in enumerate([0, -0.05, -0.05, -0.05], 1):
        boundary.prepare_stream_batch(iteration=i, leaves=leaves)
        cid = f"candidate-{i}"
        boundary.register_candidate(cid, [target], CandidateStatus.CHALLENGER, fingerprint=f"fingerprint-{i}")
        boundary.sync_candidate_outcomes({cid:candidate(cid,target,status=CandidateStatus.RETAINED,delta=delta)})
        # Repeated syncs must not double-count evidence after resume.
        boundary.sync_candidate_outcomes({cid:candidate(cid,target,status=CandidateStatus.RETAINED,delta=delta)})
        boundary.finalize_stream_batch(iteration=i, leaves=leaves, evaluation_role="stream")
        assert boundary.candidate_repetition_reason(f"fingerprint-{i}") is None
        if i < 4:
            assert target in boundary.editable_leaf_ids
    assert target not in boundary.editable_leaf_ids
    assert boundary.state["evidence"][target]["validated_outcome_score"] == -3
    assert boundary.state["evidence"][target]["successful_uses"] == 0


def test_complete_paired_identities_are_required(tmp_path):
    controller = EvolutionController(tmp_path, StabilityPolicy.from_config(config()))
    record = register(controller, 1, stats(13))
    result = stats(12)
    result["task_results"].pop("task-19")
    with pytest.raises(ValueError, match="paired task identities"):
        controller.observe_evaluation(1, result, None, allow_same_iteration=True)
    assert record.observations == []


def test_unpaired_cumulative_configuration_is_rejected(tmp_path):
    cfg = config()
    cfg["experiment"]["same_iteration_validation"] = False
    with pytest.raises(ValueError, match="same-iteration"):
        AtomicEvolutionRuntime(cfg, tmp_path)




def test_full_evaluation_reports_latest_retained_checkpoint():
    state = {"checkpoints": [
        {"iteration":i, "fingerprint":"old" if i<10 else "new", "pass_rate":0.9 if i<10 else 0.5, "checkpoint_path":f"checkpoint/{i}"}
        for i in range(1,11)
    ]}
    selected = select_smoothed_checkpoint(state=state,trigger_iteration=10,policy=PeriodicFullEvaluationPolicy.from_config(config()))
    assert selected["selected_iteration"] == 10
    assert selected["window_iterations"] == [10]


def test_selection_worker_keeps_gated_probe_policy():
    cfg = config()
    cfg["evolution_control"]["dynamic_boundary"]["initial_boundary"] = {"mode":"selected"}
    worker = evolve._selection_worker_config(cfg, probe_unit_id="probe_unit:middleware_creation", worker_name="probe")
    assert worker["evolution_control"]["stability"]["acceptance_mode"] == "gated"
    assert worker["evolution_control"]["stability"]["max_independent_hypotheses"] == 1


def test_cumulative_profile_does_not_retain_a_negative_initial_boundary_probe(tmp_path):
    controller = EvolutionController(tmp_path, StabilityPolicy.from_config(config()))
    register(controller, 1, stats(13))
    decision = controller.observe_evaluation(
        1, stats(12), None, allow_same_iteration=True, allow_retention=False,
    )
    assert decision.action == "rollback"
