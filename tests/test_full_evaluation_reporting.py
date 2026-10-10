"""Full evaluation may publish reports, never alter the evolution state."""

import json
from unittest.mock import patch

import pytest

import evolve
from evolution_strategies import AtomicEvolutionRuntime, PeriodicFullEvaluationPolicy
from test_cumulative_evolution import config, stats
from test_dynamic_boundary import write_harness


@pytest.mark.parametrize("full_score", [0.0, 1.0, None])
def test_full_results_and_failures_only_change_reporting_artifacts(tmp_path, full_score):
    cfg = config()
    cfg.update(evaluation={"backend": "harbor"}, task_names=["training-task"])
    workspace = tmp_path / "workspace"
    write_harness(workspace)
    runtime = AtomicEvolutionRuntime(cfg, tmp_path)
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    leaves = runtime.index_snapshot(input_dir, workspace, iteration=1)
    runtime.observe(1, stats(13), None)
    for name in ("task_schedule.json", "task_history.json", "iteration_scores.yaml"):
        (tmp_path / name).write_text("{}\n")
    policy = PeriodicFullEvaluationPolicy.from_config(cfg)
    evolve.record_champion_checkpoint(
        exp_dir=tmp_path, workspace_dir=workspace, iteration=10,
        pass_rate=.65, evaluation_role="stream", champion_iteration=1, policy=policy,
    )
    protected = [tmp_path / name for name in (
        "evolution_control.json", "modification_boundary_state.json",
        "task_schedule.json", "task_history.json", "iteration_scores.yaml",
    )] + [path for path in workspace.rglob("*") if path.is_file()]
    before = {path: path.read_bytes() for path in protected}
    boundary_context = runtime.modification_boundary_context(leaves)

    def evaluate(_config, **kwargs):
        isolated = kwargs["workspace_dir"]
        assert isolated != workspace
        (isolated / "systemprompt.md").write_text("side effect from full evaluation")
        if full_score is None:
            raise RuntimeError("full evaluator unavailable")
        job = kwargs["jobs_dir"] / "job"
        job.mkdir(parents=True)
        return job

    full_stats = stats(20 if full_score == 1.0 else 0)
    with patch("evolve.run_configured_evaluation", side_effect=evaluate), patch(
        "evolve.compute_stats", return_value=full_stats,
    ):
        report = evolve.run_periodic_full_evaluation(
            config=cfg, exp_dir=tmp_path, agent_config_filename="code_agent.yaml",
            iteration=10, policy=policy, task_scheduler=None,
        )
    assert report["purpose"] == "report_only"
    assert report["status"] == ("failed" if full_score is None else "completed")
    assert {path: path.read_bytes() for path in protected} == before
    reloaded = AtomicEvolutionRuntime(cfg, tmp_path)
    assert reloaded.modification_boundary_context(leaves) == boundary_context
    assert reloaded.controller.state.candidates == {}
    reporting = json.loads((tmp_path / "periodic_full_evaluation.json").read_text())
    assert reporting["evaluations"]
