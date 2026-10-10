import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.task_manifest import ManifestTask, TaskManifest
from evolution_strategies import (
    PeriodicFullEvaluationPolicy,
    build_full_evaluation_config,
    load_periodic_evaluation_state,
    record_champion_checkpoint,
    rollback_periodic_evaluation,
    select_smoothed_checkpoint,
)


def policy_config(**overrides):
    periodic = {
        "enabled": True,
        "interval_iterations": 10,
        "moving_average_window": 3,
        "selection_horizon": 10,
        "manifest_partitions": ["stream"],
    }
    periodic.update(overrides)
    return {
        "evolution_control": {
            "enabled": True,
            "periodic_full_evaluation": periodic,
        }
    }


class PeriodicEvaluationTests(unittest.TestCase):
    def test_selection_probe_is_not_a_periodic_champion_checkpoint(self):
        from evolve import checkpoint_and_run_periodic_full_evaluation

        class Boundary:
            enabled = True

            @staticmethod
            def formal_iteration_for(iteration):
                return 0

        class ControllerState:
            active_candidate_id = None
            champion_iteration = 1

        class Controller:
            state = ControllerState()

        class Runtime:
            dynamic_boundary = Boundary()
            controller = Controller()

        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp) / "workspace"
            workspace.mkdir()
            with patch("evolve.record_champion_checkpoint") as record, patch(
                "evolve.run_periodic_full_evaluation"
            ) as run_full:
                result = checkpoint_and_run_periodic_full_evaluation(
                    config={},
                    exp_dir=Path(tmp),
                    workspace_dir=workspace,
                    agent_config_filename="code_agent.yaml",
                    iteration=10,
                    pass_rate=0.5,
                    evaluation_role="stream",
                    policy=PeriodicFullEvaluationPolicy.from_config(policy_config()),
                    atomic_runtime=Runtime(),
                    task_scheduler=None,
                )

            self.assertIsNone(result)
            record.assert_not_called()
            run_full.assert_not_called()

    def test_policy_runs_every_ten_iterations(self):
        policy = PeriodicFullEvaluationPolicy.from_config(policy_config())

        self.assertFalse(policy.due(9))
        self.assertTrue(policy.due(10))
        self.assertTrue(policy.due(20))
        self.assertFalse(
            PeriodicFullEvaluationPolicy.from_config(
                {"evolution_control": {"enabled": False}}
            ).enabled
        )

    def test_selects_best_trailing_average_endpoint(self):
        scores = [0.1, 0.2, 0.9, 0.9, 0.9, 0.2, 0.1, 0.3, 0.2, 0.1]
        fingerprints = [
            "early",
            "early",
            "winner",
            "winner",
            "winner",
            "late",
            "late",
            "late",
            "latest",
            "latest",
        ]
        state = {
            "checkpoints": [
                {
                    "iteration": iteration,
                    "checkpoint_path": f"champion_checkpoints/iteration_{iteration:03d}",
                    "fingerprint": fingerprints[iteration - 1],
                    "pass_rate": score,
                }
                for iteration, score in enumerate(scores, start=1)
            ]
        }

        selection = select_smoothed_checkpoint(
            state=state,
            trigger_iteration=10,
            policy=PeriodicFullEvaluationPolicy.from_config(policy_config()),
        )

        self.assertEqual(selection["selected_iteration"], 5)
        self.assertEqual(selection["window_iterations"], [3, 4, 5])
        self.assertAlmostEqual(selection["moving_average"], 0.9)

    def test_partial_early_windows_do_not_compete_with_full_windows(self):
        scores = [0.6, 0.6, 0.6, 1.0]
        fingerprints = ["stable", "stable", "stable", "new"]
        state = {
            "checkpoints": [
                {
                    "iteration": iteration,
                    "checkpoint_path": f"checkpoint-{iteration}",
                    "fingerprint": fingerprints[iteration - 1],
                    "pass_rate": score,
                }
                for iteration, score in enumerate(scores, start=1)
            ]
        }

        selection = select_smoothed_checkpoint(
            state=state,
            trigger_iteration=10,
            policy=PeriodicFullEvaluationPolicy.from_config(policy_config()),
        )

        self.assertEqual(selection["selected_iteration"], 3)
        self.assertEqual(selection["window_iterations"], [1, 2, 3])
        self.assertAlmostEqual(selection["moving_average"], 0.6)

    def test_ties_prefer_the_newer_checkpoint(self):
        state = {
            "checkpoints": [
                {
                    "iteration": iteration,
                    "checkpoint_path": f"checkpoint-{iteration}",
                    "fingerprint": "older" if iteration <= 5 else "newer",
                    "pass_rate": 0.5,
                }
                for iteration in range(1, 11)
            ]
        }

        selection = select_smoothed_checkpoint(
            state=state,
            trigger_iteration=10,
            policy=PeriodicFullEvaluationPolicy.from_config(policy_config()),
        )

        self.assertEqual(selection["selected_iteration"], 10)
        self.assertEqual(selection["window_iterations"], [8, 9, 10])

    def test_never_mixes_scores_across_fingerprint_changes(self):
        state = {
            "checkpoints": [
                {
                    "iteration": 7,
                    "checkpoint_path": "checkpoint-7",
                    "fingerprint": "harness-a",
                    "pass_rate": 0.3,
                },
                {
                    "iteration": 8,
                    "checkpoint_path": "checkpoint-8",
                    "fingerprint": "harness-a",
                    "pass_rate": 0.5,
                },
                {
                    "iteration": 9,
                    "checkpoint_path": "checkpoint-9",
                    "fingerprint": "harness-b",
                    "pass_rate": 0.4,
                },
            ]
        }

        selection = select_smoothed_checkpoint(
            state=state,
            trigger_iteration=10,
            policy=PeriodicFullEvaluationPolicy.from_config(policy_config()),
        )

        self.assertEqual(selection["selected_iteration"], 8)
        self.assertEqual(selection["fingerprint"], "harness-a")
        self.assertEqual(selection["window_iterations"], [7, 8])
        self.assertEqual(selection["observation_count"], 2)

    def test_horizon_counts_confirmed_checkpoints_not_wall_clock_iterations(self):
        state = {
            "checkpoints": [
                {
                    "iteration": iteration,
                    "checkpoint_path": f"checkpoint-{iteration}",
                    "fingerprint": f"hash-{iteration}",
                    "pass_rate": 0.5,
                }
                for iteration in range(1, 11)
            ]
        }

        selection = select_smoothed_checkpoint(
            state=state,
            trigger_iteration=20,
            policy=PeriodicFullEvaluationPolicy.from_config(policy_config()),
        )

        self.assertIsNotNone(selection)
        self.assertEqual(selection["selected_iteration"], 10)

    def test_records_only_an_immutable_checkpoint_for_each_iteration(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            workspace = exp_dir / "workspace"
            workspace.mkdir()
            workspace.joinpath("systemprompt.md").write_text(
                "Be precise.\n", encoding="utf-8"
            )
            policy = PeriodicFullEvaluationPolicy.from_config(policy_config())

            first = record_champion_checkpoint(
                exp_dir=exp_dir,
                workspace_dir=workspace,
                iteration=1,
                formal_iteration=1,
                pass_rate=0.4,
                evaluation_role="stream",
                champion_iteration=1,
                policy=policy,
            )
            second = record_champion_checkpoint(
                exp_dir=exp_dir,
                workspace_dir=workspace,
                iteration=1,
                pass_rate=0.5,
                evaluation_role="probation",
                champion_iteration=2,
                policy=policy,
            )
            state = load_periodic_evaluation_state(exp_dir, policy)

            self.assertEqual(first["fingerprint"], second["fingerprint"])
            self.assertEqual(len(state["checkpoints"]), 1)
            self.assertEqual(state["checkpoints"][0]["pass_rate"], 0.5)
            self.assertEqual(state["checkpoints"][0]["formal_iteration"], 1)
            self.assertTrue(
                exp_dir.joinpath(second["checkpoint_path"], "systemprompt.md").exists()
            )

    def test_full_manifest_evaluation_uses_stream_pool_not_heldout(self):
        manifest = TaskManifest(
            path=Path("manifest.yaml"),
            sha256="hash",
            dataset="terminal-bench-2",
            partitions={
                "stream": (ManifestTask("task-a"), ManifestTask("task-b")),
                "probation": (ManifestTask("task-p"),),
                "heldout": (ManifestTask("task-h"),),
            },
        )
        config = {
            "evaluation": {
                "backend": "harbor",
                "harbor": {"task_schedule": {"manifest_path": "manifest.yaml"}},
            },
            "task_names": ["current-mini-batch"],
            "exclude_task_names": ["task-b"],
        }

        full, task_ids = build_full_evaluation_config(
            config,
            manifest=manifest,
            policy=PeriodicFullEvaluationPolicy.from_config(policy_config()),
        )

        self.assertEqual(task_ids, ["task-a", "task-b"])
        self.assertEqual(full["task_names"], ["task-a", "task-b"])
        self.assertEqual(full["exclude_task_names"], [])
        self.assertNotIn("task_schedule", full["evaluation"]["harbor"])
        self.assertIn("task_schedule", config["evaluation"]["harbor"])

    def test_full_harbor_evaluation_without_manifest_clears_search_subset(self):
        config = {
            "evaluation": {"backend": "harbor"},
            "task_names": ["ordinary-search-task"],
            "exclude_task_names": ["unsupported-task"],
        }

        full, task_ids = build_full_evaluation_config(
            config,
            manifest=None,
            policy=PeriodicFullEvaluationPolicy.from_config(policy_config()),
        )

        self.assertIsNone(task_ids)
        self.assertEqual(full["task_names"], [])
        self.assertEqual(full["exclude_task_names"], ["unsupported-task"])
        self.assertEqual(config["task_names"], ["ordinary-search-task"])

    def test_periodic_run_is_isolated_persisted_and_idempotent(self):
        from evolve import run_periodic_full_evaluation

        scores = [0.1, 0.2, 0.9, 0.9, 0.9, 0.2, 0.1, 0.3, 0.2, 0.1]
        policy = PeriodicFullEvaluationPolicy.from_config(policy_config())
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            workspace = exp_dir / "live-workspace"
            workspace.mkdir()
            for iteration, score in enumerate(scores, start=1):
                workspace.joinpath("systemprompt.md").write_text(
                    f"harness-{iteration}\n", encoding="utf-8"
                )
                record_champion_checkpoint(
                    exp_dir=exp_dir,
                    workspace_dir=workspace,
                    iteration=iteration,
                    pass_rate=score,
                    evaluation_role="stream",
                    champion_iteration=iteration,
                    policy=policy,
                )

            def fake_evaluation(full_config, **kwargs):
                self.assertEqual(full_config["task_names"], [])
                selected_workspace = kwargs["workspace_dir"]
                self.assertEqual(
                    selected_workspace.joinpath("systemprompt.md").read_text(
                        encoding="utf-8"
                    ),
                    "harness-5\n",
                )
                job_dir = kwargs["jobs_dir"] / "fake-job"
                job_dir.mkdir(parents=True)
                return job_dir

            stats = {
                "pass_rate": 0.42,
                "n_pass": 42,
                "n_fail": 58,
                "n_exception": 0,
                "n_total": 100,
                "task_results": {},
            }
            config = {
                "evaluation": {"backend": "harbor"},
                "task_names": ["mini-batch"],
                "exclude_task_names": [],
                "harbor": {"k": 1},
            }
            with (
                patch(
                    "evolve.run_configured_evaluation",
                    side_effect=fake_evaluation,
                ) as evaluate,
                patch("evolve.compute_stats", return_value=stats),
                patch(
                    "evolve.augment_evaluation_stats",
                    side_effect=lambda _config, _job_dir, value: value,
                ),
            ):
                result = run_periodic_full_evaluation(
                    config=config,
                    exp_dir=exp_dir,
                    agent_config_filename="code_agent.yaml",
                    iteration=10,
                    policy=policy,
                    task_scheduler=None,
                )
                repeated = run_periodic_full_evaluation(
                    config=config,
                    exp_dir=exp_dir,
                    agent_config_filename="code_agent.yaml",
                    iteration=10,
                    policy=policy,
                    task_scheduler=None,
                )

            self.assertEqual(evaluate.call_count, 1)
            self.assertEqual(result["selected_iteration"], 5)
            self.assertEqual(result["pass_rate"], 0.42)
            self.assertEqual(repeated, result)
            state = load_periodic_evaluation_state(exp_dir, policy)
            self.assertEqual(state["best_full_evaluation"], result)
            self.assertTrue(
                exp_dir.joinpath(
                    "periodic_full_evaluation", "iteration_010", "result.json"
                ).exists()
            )

    def test_resume_archives_future_checkpoint_lineage(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            workspace = exp_dir / "workspace"
            workspace.mkdir()
            workspace.joinpath("systemprompt.md").write_text("v1\n", encoding="utf-8")
            policy = PeriodicFullEvaluationPolicy.from_config(policy_config())
            record_champion_checkpoint(
                exp_dir=exp_dir,
                workspace_dir=workspace,
                iteration=1,
                pass_rate=0.1,
                evaluation_role="stream",
                champion_iteration=1,
                policy=policy,
            )
            workspace.joinpath("systemprompt.md").write_text("v2\n", encoding="utf-8")
            future = record_champion_checkpoint(
                exp_dir=exp_dir,
                workspace_dir=workspace,
                iteration=2,
                pass_rate=0.2,
                evaluation_role="stream",
                champion_iteration=2,
                policy=policy,
            )

            rollback_periodic_evaluation(exp_dir, 2)
            state = load_periodic_evaluation_state(exp_dir, policy)

            self.assertEqual([item["iteration"] for item in state["checkpoints"]], [1])
            self.assertFalse(exp_dir.joinpath(future["checkpoint_path"]).exists())
            self.assertTrue(exp_dir.joinpath("stale_periodic_evaluation").exists())


if __name__ == "__main__":
    unittest.main()
