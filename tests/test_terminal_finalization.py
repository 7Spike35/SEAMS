import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import yaml

import evolve
from evolution_strategies import EvolutionDecision


class TerminalFinalizationTests(unittest.TestCase):
    def test_rejected_challenger_is_restored_before_analysis(self):
        runtime = Mock()
        runtime.apply_buffer_decision.return_value = (
            "Stability gate rejected the Challenger and restored Champion"
        )
        decision = EvolutionDecision(
            action="rollback",
            reason="paired probation regressed",
            freeze_evolution=True,
            rollback_iteration=1,
            candidate_id="candidate-1",
        )

        result = evolve.apply_early_stability_decision(
            runtime,
            iteration=3,
            workspace_dir=Path("/tmp/workspace"),
            decision=decision,
        )

        self.assertIn("restored Champion", result)
        runtime.apply_buffer_decision.assert_called_once_with(
            iteration=3,
            workspace_dir=Path("/tmp/workspace"),
            decision=decision,
        )

    def test_non_rollback_decision_is_not_pre_applied(self):
        runtime = Mock()
        decision = EvolutionDecision(
            action="probation",
            reason="first validation window passed",
            freeze_evolution=True,
        )

        result = evolve.apply_early_stability_decision(
            runtime,
            iteration=3,
            workspace_dir=Path("/tmp/workspace"),
            decision=decision,
        )

        self.assertIsNone(result)
        runtime.apply_buffer_decision.assert_not_called()

    def test_compute_stats_returns_json_safe_timeout_tasks(self):
        with tempfile.TemporaryDirectory() as tmp:
            job_dir = Path(tmp)
            for task_name in ("task-b", "task-a"):
                trial = job_dir / task_name
                trial.mkdir()
                (trial / "result.json").write_text("{}", encoding="utf-8")
                (trial / "exception.txt").write_text(
                    "HarborJobTimeoutError: Timeout", encoding="utf-8"
                )

            stats = evolve.compute_stats(job_dir)

            self.assertEqual(stats["timeout_tasks"], ["task-a", "task-b"])
            self.assertFalse(stats["harness_load_failure"])
            self.assertIsNone(stats["harness_load_failure_reason"])
            json.dumps(stats)

    def test_compute_stats_identifies_deterministic_harness_load_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            job_dir = Path(tmp)
            for task_name in ("task-a", "task-b"):
                trial = job_dir / task_name
                trial.mkdir()
                (trial / "result.json").write_text("{}", encoding="utf-8")
                (trial / "exception.txt").write_text(
                    "Traceback (most recent call last):\n"
                    "  File \"agent_loader.py\", line 8, in load_agent\n"
                    "    import middleware.generated_guard\n"
                    "ModuleNotFoundError: No module named "
                    "'middleware.generated_guard'\n",
                    encoding="utf-8",
                )

            stats = evolve.compute_stats(job_dir)

            self.assertTrue(stats["harness_load_failure"])
            self.assertEqual(
                stats["harness_load_failure_reason"],
                "ModuleNotFoundError: no module named",
            )

    def test_compute_stats_identifies_missing_middleware_symbol(self):
        with tempfile.TemporaryDirectory() as tmp:
            job_dir = Path(tmp)
            for task_name in ("task-a", "task-b"):
                trial = job_dir / task_name
                trial.mkdir()
                (trial / "result.json").write_text("{}", encoding="utf-8")
                (trial / "exception.txt").write_text(
                    "Traceback (most recent call last):\n"
                    "  File \"agent_loader.py\", line 12, in load_agent\n"
                    "    middleware_cls = module.GeneratedGuard\n"
                    "AttributeError: module 'middleware.generated_guard' "
                    "has no attribute 'GeneratedGuard'\n",
                    encoding="utf-8",
                )

            stats = evolve.compute_stats(job_dir)

            self.assertTrue(stats["harness_load_failure"])
            self.assertEqual(
                stats["harness_load_failure_reason"],
                "AttributeError: has no attribute",
            )

    def test_compute_stats_prefers_exception_over_zero_reward(self):
        with tempfile.TemporaryDirectory() as tmp:
            job_dir = Path(tmp)
            timed_out = job_dir / "timed-out-task"
            timed_out.joinpath("verifier").mkdir(parents=True)
            timed_out.joinpath("result.json").write_text("{}", encoding="utf-8")
            timed_out.joinpath("verifier/reward.txt").write_text(
                "0", encoding="utf-8"
            )
            timed_out.joinpath("exception.txt").write_text(
                "AgentTimeoutError: runtime exceeded", encoding="utf-8"
            )
            failed = job_dir / "ordinary-failure"
            failed.joinpath("verifier").mkdir(parents=True)
            failed.joinpath("result.json").write_text("{}", encoding="utf-8")
            failed.joinpath("verifier/reward.txt").write_text("0", encoding="utf-8")

            stats = evolve.compute_stats(job_dir)

            self.assertEqual(stats["n_exception"], 1)
            self.assertEqual(stats["n_fail"], 1)
            self.assertEqual(stats["task_results"]["timed-out-task"], "exception")
            self.assertEqual(stats["exception_types"], {"AgentTimeoutError": 1})

    def test_score_update_is_idempotent_for_same_iteration_and_role(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            job_dir = exp_dir / "job"
            job_dir.mkdir()
            config = {"_meta": {"_name": "test"}}
            stats = {
                "k": 1,
                "n_exception": 0,
                "task_results": {"heldout": "pass"},
            }

            for pass_rate in (0.5, 1.0):
                evolve.update_iteration_scores(
                    exp_dir,
                    config,
                    7,
                    pass_rate,
                    int(pass_rate),
                    1,
                    job_dir,
                    stats=stats,
                    evaluation_role="heldout",
                )

            data = yaml.safe_load(
                (exp_dir / "iteration_scores.yaml").read_text(encoding="utf-8")
            )
            self.assertEqual(len(data["scores"]), 1)
            self.assertEqual(data["scores"][0]["pass_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
