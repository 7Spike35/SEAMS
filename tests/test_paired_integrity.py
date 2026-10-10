"""Invalid measurements cannot become leaf evidence or installed candidates."""

import copy
import json
import shutil

import pytest

import evolve
from evolution_strategies import AtomicEvolutionRuntime
from evolution_strategies.stability import EvolutionController, StabilityPolicy, validate_paired_stats
from test_cumulative_evolution import config, stats
from test_dynamic_boundary import write_harness


def prepared_candidate(tmp_path):
    workspace = tmp_path / "workspace"
    write_harness(workspace)
    snapshot = tmp_path / "runs/iteration_001/input/workspace"
    shutil.copytree(workspace, snapshot)
    runtime = AtomicEvolutionRuntime(config(), tmp_path)
    runtime.index_snapshot(snapshot.parent, snapshot, iteration=1)
    prompt = workspace / "systemprompt.md"
    prompt.write_text(prompt.read_text().replace("Verify", "Updated Verify"))
    registration = runtime.register_produced_candidate(
        iteration=1, stats=stats(13), snapshot_dir=snapshot, workspace_dir=workspace,
    )
    assert registration.candidate_id
    return runtime, registration, workspace, snapshot


@pytest.mark.parametrize("error", [RuntimeError("evaluator exited"), KeyboardInterrupt()])
def test_validation_abort_restores_workspace_without_negative_leaf_evidence(tmp_path, error):
    runtime, registration, workspace, snapshot = prepared_candidate(tmp_path)
    evidence_before = copy.deepcopy(runtime.dynamic_boundary.state["evidence"])
    with pytest.raises(type(error)):
        with runtime.paired_validation_guard(iteration=1, workspace_dir=workspace):
            raise error
    assert (workspace / "systemprompt.md").read_text() == (snapshot / "systemprompt.md").read_text()
    reloaded = AtomicEvolutionRuntime(config(), tmp_path)
    record = reloaded.controller.state.candidates[registration.candidate_id]
    assert record.status == "rolled_back"
    assert record.evaluation_error and not record.observations
    assert reloaded.controller.state.active_candidate_id is None
    assert reloaded.dynamic_boundary.state["evidence"] == evidence_before
    fingerprint = reloaded.dynamic_boundary.state["candidate_fingerprints"][record.candidate_id]
    assert reloaded.dynamic_boundary.candidate_repetition_reason(fingerprint) is None
    result = json.loads((tmp_path / "runs/iteration_001/validation/result.json").read_text())
    assert result["evaluation_valid"] is False and result["resume_iteration"] == 1


def test_failure_after_partial_decision_restores_both_controllers(tmp_path):
    runtime, registration, workspace, _ = prepared_candidate(tmp_path)
    before = copy.deepcopy(runtime.dynamic_boundary.state["evidence"])
    with pytest.raises(RuntimeError, match="publish failed"):
        with runtime.paired_validation_guard(iteration=1, workspace_dir=workspace):
            runtime.observe(1, stats(12), None, paired_boundary_evidence=True, allow_same_iteration=True)
            raise RuntimeError("publish failed")
    assert runtime.controller.state.champion_candidate_id is None
    assert runtime.controller.state.candidates[registration.candidate_id].status == "rolled_back"
    assert runtime.dynamic_boundary.state["evidence"] == before


@pytest.mark.parametrize("defect", ["nan", "counter", "missing_task", "rollouts", "infra", "missing_load_failure_task"])
def test_invalid_results_do_not_enter_controller_observations(tmp_path, defect):
    runtime, registration, workspace, _ = prepared_candidate(tmp_path)
    result = stats(12)
    if defect == "nan":
        result["pass_rate"] = float("nan")
    elif defect == "counter":
        result["n_pass"] += 1
    elif defect == "rollouts":
        result["trial_counts"] = {task: 1 for task in result["task_results"]}
        result["trial_counts"]["task-0"] = 2
    elif defect == "infra":
        result["infrastructure_error_tasks"] = ["task-19"]
    else:
        result["task_results"].pop("task-19")
        result["harness_load_failure"] = defect == "missing_load_failure_task"
    with pytest.raises(ValueError):
        with runtime.paired_validation_guard(iteration=1, workspace_dir=workspace):
            runtime.observe(1, result, None, paired_boundary_evidence=True, allow_same_iteration=True)
    assert not runtime.controller.state.candidates[registration.candidate_id].observations


def test_rollout_count_check_requires_every_sample_of_every_task():
    result = stats(12)
    result["k"] = 2
    result["trial_counts"] = {task: 2 for task in result["task_results"]}
    validate_paired_stats(result, result["task_results"], expected_k=2)
    result["trial_counts"]["task-0"] = 1
    with pytest.raises(ValueError, match="rollouts"):
        validate_paired_stats(result, result["task_results"], expected_k=2)


def test_actual_api_outage_is_not_harness_load_evidence(tmp_path):
    for task in ("task-a", "task-b"):
        trial = tmp_path / task
        trial.mkdir()
        (trial / "result.json").write_text("{}")
        (trial / "exception.txt").write_text("APIConnectionError: service unavailable")
    result = evolve.compute_stats(tmp_path)
    assert result["infrastructure_error_tasks"] == ["task-a", "task-b"]
    assert result["trial_counts"] == {"task-a": 1, "task-b": 1}
    assert not result["harness_load_failure"]
    with pytest.raises(ValueError, match="infrastructure"):
        validate_paired_stats(result, result["task_results"])


@pytest.mark.parametrize("stdout", [
    "collected 4 items\n\n../tests/test_outputs.py ..F",
    "collected 2 items\n/tests/test_outputs.py::test_first PASSED [ 50%]\n",
    "collected 1 item\n\x1b[32m/tests/test_outputs.py\x1b[0m F [100%]\n",
    "collecting ... collected 6 items\n\n"
    "../tests/test_outputs.py::test_weights_file_exists PASSED [ 16%]\n"
    "../tests/test_outputs.py::test_cli_tool_output ",
    "\x1b[1mcollecting ... \x1b[0mcollected 2 items\n"
    "../tests/test_outputs.py::test_first FAILED [ 50%]\n",
])
def test_test_execution_timeout_remains_zero_score_without_invalidating_batch(tmp_path, stdout):
    trial = tmp_path / "task__AbC123"
    (trial / "verifier").mkdir(parents=True)
    (trial / "result.json").write_text(json.dumps({"task_name": "task", "finished_at": "done"}))
    (trial / "exception.txt").write_text("VerifierTimeoutError: execution timed out after 900 seconds")
    (trial / "verifier/test-stdout.txt").write_text(stdout)
    result = evolve.compute_stats(tmp_path)
    assert result["task_results"] == {"task": "exception"}
    assert result["pass_rate"] == 0 and result["n_exception"] == 1
    assert result["exception_types"] == {"VerifierTimeoutError": 1}
    assert result["timeout_tasks"] == ["task"]
    assert result["verifier_execution_timeout_tasks"] == ["task"]
    assert not result["infrastructure_error_tasks"]
    assert not result["harness_load_failure"]
    validate_paired_stats(result, ["task"])


@pytest.mark.parametrize("stdout", [
    None,
    "Downloading scipy (33MiB)\n",
    "================ test session starts ================\n",
    "collected 4 items\n",
    "collected 2 items\n/tests/test_outputs.py EE\n",
    "collected 0 items / 1 error\n",
    "collecting ... collected 1 item\n../tests/test_outputs.py::test_first ",
    "collecting ... collected 2 items\n../tests/test_outputs.py::test_first ERROR [ 50%]\n",
    "collecting ... collected 0 items / 1 error\n",
])
def test_setup_or_unproven_verifier_timeout_does_not_stop_evaluation(tmp_path, stdout):
    trial = tmp_path / "task__AbC123"
    (trial / "verifier").mkdir(parents=True)
    (trial / "result.json").write_text(json.dumps({"task_name": "task", "finished_at": "done"}))
    (trial / "exception.txt").write_text("VerifierTimeoutError: execution timed out after 900 seconds")
    if stdout is not None:
        (trial / "verifier/test-stdout.txt").write_text(stdout)
    result = evolve.compute_stats(tmp_path)
    assert result["task_results"] == {"task": "exception"}
    assert result["pass_rate"] == 0 and result["n_exception"] == 1
    assert result["exception_types"] == {"VerifierTimeoutError": 1}
    assert result["timeout_tasks"] == ["task"]
    assert not result["infrastructure_error_tasks"]
    assert not result["verifier_execution_timeout_tasks"]
    validate_paired_stats(result, ["task"])


@pytest.mark.parametrize("exception_type", ["AgentTimeoutError", "VerifierTimeoutError"])
@pytest.mark.parametrize("timeout_count", [1, 20])
def test_timeout_results_complete_paired_candidate_without_rollback(tmp_path, exception_type, timeout_count):
    runtime, registration, workspace, _ = prepared_candidate(tmp_path)
    candidate_bytes = (workspace / "systemprompt.md").read_bytes()
    job = tmp_path / "benchmark"
    for i in range(20):
        trial = job / f"task-{i}__AbC123"
        (trial / "verifier").mkdir(parents=True)
        (trial / "result.json").write_text(json.dumps({"task_name": f"task-{i}", "finished_at": "done"}))
        if i < timeout_count:
            (trial / "exception.txt").write_text(f"{exception_type}: budget exhausted")
        else:
            (trial / "verifier/reward.txt").write_text("1")
    result = evolve.compute_stats(job)
    assert result["n_exception"] == timeout_count
    assert result["pass_rate"] == (20 - timeout_count) / 20
    with runtime.paired_validation_guard(iteration=1, workspace_dir=workspace):
        decision = runtime.observe(1, result, None, paired_boundary_evidence=True, allow_same_iteration=True)
    assert decision.action == "retain"
    assert runtime.controller.state.candidates[registration.candidate_id].status == "retained"
    assert len(runtime.controller.state.candidates[registration.candidate_id].observations) == 1
    assert (workspace / "systemprompt.md").read_bytes() == candidate_bytes


@pytest.mark.parametrize("reward", [None, "nan", "inf", "not-a-number"])
def test_missing_and_invalid_rewards_cannot_be_counted_as_task_failures(tmp_path, reward):
    trial = tmp_path / "task__AbC123"
    trial.mkdir()
    (trial / "result.json").write_text(json.dumps({"task_name": "authoritative-task"}))
    if reward is not None:
        (trial / "verifier").mkdir()
        (trial / "verifier/reward.txt").write_text(reward)
    result = evolve.compute_stats(tmp_path)
    assert result["invalid_result_tasks"] == ["authoritative-task"]
    with pytest.raises(ValueError, match="invalid/missing"):
        validate_paired_stats(result, ["authoritative-task"])


def test_corrupt_control_state_does_not_silently_restart_evolution(tmp_path):
    (tmp_path / "evolution_control.json").write_text('{"truncated":')
    with pytest.raises(RuntimeError, match="unreadable"):
        EvolutionController(tmp_path, StabilityPolicy.from_config(config()))


def test_prompt_does_not_exclude_variable_outcomes_or_hide_harness_errors(tmp_path):
    result = stats(12, 1)
    result["exception_types"] = {"ModuleNotFoundError": 1}
    stability = evolve.compute_task_stability({"variable": [[1,"pass"],[2,"fail"],[3,"pass"]], "broken": [[1,"exception"]]})
    query = evolve.build_evolution_query(
        iteration=1, stats=result, job_dir=tmp_path, iteration_dir=tmp_path,
        prev_stats=None, diff=None, stability=stability, best_ever=None, scores_trend=None,
    )
    assert "should NOT be optimization targets" not in query
    assert "NOT agent capability issues" not in query
    assert "Variable-outcome tasks remain valid" in query


@pytest.mark.parametrize("reward", ["0", "1"])
@pytest.mark.parametrize("wrapper", [False, True])
def test_terminal_agent_api_error_invalidates_even_if_harbor_reports_reward(tmp_path, reward, wrapper):
    trial = tmp_path / "task__AbC123"
    (trial / "agent").mkdir(parents=True)
    (trial / "verifier").mkdir()
    (trial / "result.json").write_text(json.dumps({"task_name": "task", "finished_at": "done"}))
    (trial / "verifier/reward.txt").write_text(reward)
    text = "Traceback (most recent call last):\nopenai.APIConnectionError: Connection error.\n"
    if wrapper:
        text += "\nThe above exception was the direct cause of the following exception:\n\nTraceback (most recent call last):\nRuntimeError: Error in agent execution: Connection error.\n"
    (trial / "agent/nexau.txt").write_text(text)
    result = evolve.compute_stats(tmp_path)
    assert result["n_pass"] == int(reward)  # Preserve the raw reward.
    assert result["n_exception"] == 0
    assert result["infrastructure_error_tasks"] == ["task"]
    assert not result["harness_load_failure"]
    with pytest.raises(ValueError, match="infrastructure"):
        validate_paired_stats(result, ["task"])


@pytest.mark.parametrize("tail", [
    "Retry succeeded.\nTask completed.\n",
    "Traceback (most recent call last):\nRuntimeError: Error in agent execution: Tool failed.\n",
])
def test_recovered_api_retry_is_not_terminal_failure(tmp_path, tail):
    trial = tmp_path / "task__AbC123"
    (trial / "agent").mkdir(parents=True)
    (trial / "verifier").mkdir()
    (trial / "result.json").write_text(json.dumps({"task_name": "task", "finished_at": "done"}))
    (trial / "verifier/reward.txt").write_text("0")
    (trial / "agent/nexau.txt").write_text(
        "Traceback (most recent call last):\nopenai.APIConnectionError: Connection error.\n" + tail
    )
    result = evolve.compute_stats(tmp_path)
    assert not result["infrastructure_error_tasks"]
    validate_paired_stats(result, ["task"])
