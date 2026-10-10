import json
import os
from unittest.mock import patch
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import evolve
from benchmarks.task_manifest import TaskBatchScheduler, load_task_manifest
from experiment_modes import validate_mode_config
from evolution_strategies import (
    AtomicEvolutionRuntime,
    build_fixed_leaf_schema,
    build_probe_units,
)


class TerminalBenchBatchConfigTests(unittest.TestCase):
    def setUp(self):
        self.project_root = Path(__file__).resolve().parents[1]
        self.formal_path = self.project_root / (
            "configs/seams.yaml"
        )


    def test_formal_harbor_command_doubles_trial_timeouts(self):
        # A configuration-only test must not depend on a developer .env.
        with patch.dict(os.environ, {
            "VLLM_MODEL": "test-model", "VLLM_API_KEY": "EMPTY",
            "VLLM_ACTOR_HOST": "127.0.0.1", "VLLM_ACTOR_PORT": "8000",
            "VLLM_EVOLVE_HOST": "127.0.0.1", "VLLM_EVOLVE_PORT": "8000",
        }):
            config = evolve.load_config(str(self.formal_path))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            command = evolve._build_harbor_cmd(
                config,
                root / "workspace",
                "code_agent.yaml",
                root / "runs",
            )

        option = command.index("--timeout-multiplier")
        self.assertEqual(command[option + 1], "2.0")

    def test_agent_and_verifier_timeouts_are_independent_effective_caps(self):
        config = evolve.load_config(
            str(
                self.project_root
                / "configs/seams.yaml"
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            command = evolve._build_harbor_cmd(
                config,
                root / "workspace",
                "code_agent.yaml",
                root / "runs",
            )
            option = command.index("--config")
            job_config = evolve.yaml.safe_load(
                Path(command[option + 1]).read_text(encoding="utf-8")
            )

        self.assertEqual(config["harbor"]["verifier_timeout_seconds"], 900)
        self.assertEqual(config["harbor"]["agent_timeout_seconds"], 3600)
        self.assertEqual(config["harbor"]["n_concurrent"], 10)
        self.assertEqual(job_config["verifier"]["max_timeout_sec"], 450.0)
        self.assertEqual(job_config["agents"][0]["max_timeout_sec"], 1800.0)
        self.assertEqual(job_config["agents"][0]["name"], "nexau")
        self.assertEqual(
            job_config["agents"][0]["kwargs"]["config_path"],
            str((root / "workspace" / "code_agent.yaml").resolve()),
        )
        self.assertNotIn("--agent", command)
        self.assertNotIn("--model", command)
        self.assertNotIn("--ak", command)



    def test_free_selection_worker_exposes_full_eligible_atomic_universe(self):
        config_path = (
            self.project_root
            / "configs/seams.yaml"
        )
        config = evolve.load_config(str(config_path))
        self.assertTrue(evolve._initial_boundary_selection_enabled(config))

        worker = evolve._free_selection_worker_config(
            config,
            pre_iteration=7,
            probe_task_count=4,
            worker_name="probe-worker",
            blocked_leaf_ids=["leaf-z", "leaf-a", "leaf-z"],
            leaf_schema=build_fixed_leaf_schema(
                self.project_root / "agents/code_agent_simple"
            ),
            soft_frontier_leaf_ids=["leaf-frontier-a", "leaf-frontier-b"],
            visited_leaf_ids=["leaf-a"],
            visit_counts={"leaf-a": 3},
            visit_capped_leaf_ids=["leaf-a"],
        )
        dynamic = worker["evolution_control"]["dynamic_boundary"]
        stability = worker["evolution_control"]["stability"]
        self.assertFalse(dynamic["enabled"])
        self.assertEqual(
            dynamic["initial_boundary"], {"mode": "random"}
        )
        self.assertIsNone(stability["max_leaf_changes"])
        self.assertFalse(stability["require_leaf_targets"])
        self.assertTrue(stability["auto_rollback"])
        worker_meta = worker["_free_initial_boundary_worker"]
        self.assertEqual(worker_meta["selection_protocol_version"], 5)
        self.assertEqual(worker_meta["max_modifications_per_leaf"], 2)
        self.assertEqual(worker_meta["pre_iteration"], 7)
        self.assertEqual(worker_meta["probe_task_count"], 4)
        self.assertEqual(worker_meta["blocked_leaf_ids"], ["leaf-a", "leaf-z"])
        self.assertEqual(
            worker_meta["soft_frontier_leaf_ids"],
            ["leaf-frontier-a", "leaf-frontier-b"],
        )
        self.assertEqual(worker_meta["visited_leaf_ids"], ["leaf-a"])
        self.assertEqual(worker_meta["visit_counts"], {"leaf-a": 3})
        self.assertEqual(worker_meta["visit_capped_leaf_ids"], ["leaf-a"])
        self.assertGreater(worker_meta["leaf_universe_count"], 0)
        self.assertEqual(worker["max_iterations"], 1)
        self.assertFalse(evolve._initial_boundary_selection_enabled(worker))
        evolve_patch = worker["evolve_agent"]
        self.assertEqual(
            evolve_patch["system_prompt"],
            "./evolve_free_selection_prompt.md",
        )
        self.assertEqual(evolve_patch["skills"], [])
        tool_names = {item["name"] for item in evolve_patch["tools"]}
        self.assertIn("inspect_atomic_leaf", tool_names)
        self.assertIn("edit_atomic_leaf", tool_names)
        prompt = (
            self.project_root
            / "agents/evolve_agent/evolve_free_selection_prompt.md"
        ).read_text(encoding="utf-8")
        self.assertIn("atomic_leaves.json", prompt)
        self.assertIn("no dynamic modification boundary B_t", prompt)
        self.assertIn("You are the NexAU Evolution Engine", prompt)
        self.assertIn("maximize pass@1", prompt)
        self.assertIn("## Evidence driven", prompt)
        self.assertIn("# Atomic exploration and Harness components", prompt)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_dir = root / "runs/iteration_001/input"
            snapshot = input_dir / "workspace"
            snapshot.mkdir(parents=True)
            (snapshot / "systemprompt.md").write_text(
                "baseline", encoding="utf-8"
            )
            runtime = AtomicEvolutionRuntime(worker, root)
            indexed = runtime.index_snapshot(input_dir, snapshot, iteration=1)
            self.assertIsNotNone(indexed)
            self.assertTrue((input_dir / "atomic_leaves.json").exists())
            self.assertTrue((input_dir / "modification_boundary.json").exists())
            self.assertTrue((root / "atomic_leaf_schema.json").exists())

    def test_free_selection_masks_only_fully_retired_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            (workspace / "systemprompt.md").write_text(
                "baseline\n",
                encoding="utf-8",
            )
            (workspace / "code_agent.yaml").write_text(
                "system_prompt: systemprompt.md\n"
                "tools: []\n",
                encoding="utf-8",
            )
            schema = build_fixed_leaf_schema(workspace)

        system_prompt_leaf = "system_rules:systemprompt.md#root"
        self.assertEqual(
            evolve._fully_retired_file_paths(schema, {system_prompt_leaf}),
            ["systemprompt.md"],
        )
        self.assertEqual(
            evolve._fully_retired_file_paths(
                schema,
                {"system_rules:code_agent.yaml#$.system_prompt"},
            ),
            [],
        )

        query = evolve.build_evolution_query(
            iteration=1,
            stats={
                "pass_rate": 0.0,
                "n_pass": 0,
                "n_fail": 1,
                "n_exception": 0,
                "n_total": 1,
                "exception_types": {},
                "task_results": {"task": "fail"},
            },
            job_dir=Path("job"),
            iteration_dir=Path("runs/iteration_001"),
            prev_stats=None,
            diff=None,
            stability=None,
            best_ever=None,
            scores_trend=None,
            free_initial_boundary_exploration=True,
            free_initial_boundary_read_only_paths=["systemprompt.md"],
            free_initial_boundary_frontier_leaf_ids=[
                "tool:tools/example.py#run"
            ],
            free_initial_boundary_blocked_leaf_ids=[system_prompt_leaf],
            free_initial_boundary_visit_capped_leaf_ids=[system_prompt_leaf],
            free_initial_boundary_visit_counts={system_prompt_leaf: 3},
            free_initial_boundary_visited_count=1,
            free_initial_boundary_universe_count=25,
        )
        self.assertIn("`workspace/systemprompt.md`", query)
        self.assertIn(system_prompt_leaf, query)
        self.assertIn("recommended, not a write-permission boundary", query)
        self.assertIn("Retired after exhausting", query)
        self.assertIn("1/25", query)

    def test_free_selection_soft_frontier_is_deterministic_and_never_permission(self):
        universe = {"leaf-a", "leaf-b", "leaf-c", "leaf-d"}
        first = evolve._soft_frontier_leaf_ids(
            universe,
            visited_leaf_ids=["leaf-a"],
            blocked_leaf_ids=["leaf-b"],
            seed="paper-seed",
            frontier_size=2,
        )
        second = evolve._soft_frontier_leaf_ids(
            reversed(sorted(universe)),
            visited_leaf_ids=["leaf-a"],
            blocked_leaf_ids=["leaf-b"],
            seed="paper-seed",
            frontier_size=2,
        )
        self.assertEqual(first, second)
        self.assertEqual(set(first), {"leaf-c", "leaf-d"})

    def test_v4_free_selection_artifact_rejects_fake_full_coverage(self):
        payload = {
            "schema_version": 4,
            "selection": {
                "qualified_leaf_ids": ["leaf-a"],
                "permanently_locked_leaf_ids": [],
                "pre_iteration_outcomes": {
                    "pre_iteration_001": {
                        "candidate_status": "champion",
                        "outcome": "positive",
                        "global_delta": 0.25,
                        "changed_leaf_ids": ["leaf-a"],
                        "h0_fingerprint": "same-h0",
                    }
                },
                "criteria": {
                    "selection_strategy": "free_diff_attribution",
                    "attribution_method": "post_hoc_atomic_diff",
                    "paired_global_delta": "> 0",
                    "probe_harness_retained": False,
                    "pre_iterations": 1,
                    "max_modifications_per_leaf": 3,
                    "execution_mode": "serial",
                    "worker_concurrency": 1,
                    "full_leaf_coverage_required": True,
                    "frontier_is_write_boundary": False,
                },
            },
            "coverage": {
                "pre_iterations_completed": 1,
                "untested_pre_iteration_ids": [],
                "selection_visit_counts": {"leaf-a": 1},
                "touched_leaf_ids": ["leaf-a"],
                "untouched_leaf_ids": [],
                "visit_capped_leaf_ids": [],
                "leaf_universe_count": 2,
                "leaf_universe_ids": ["leaf-a", "leaf-b"],
            },
            "workers": [
                {
                    "pre_iteration": 1,
                    "blocked_leaf_ids_at_launch": [],
                    "editable_leaf_ids_at_launch": ["leaf-a", "leaf-b"],
                    "soft_frontier_leaf_ids_at_launch": ["leaf-a", "leaf-b"],
                }
            ],
        }
        with self.assertRaisesRegex(RuntimeError, "complete leaf universe"):
            evolve._validate_parallel_selection_artifact(payload)

    def test_v4_free_selection_artifact_accepts_actual_full_coverage(self):
        universe = {"leaf-a", "leaf-b"}
        seed = "paper-seed"
        first_frontier = evolve._soft_frontier_leaf_ids(
            universe,
            seed=seed,
            frontier_size=2,
        )
        second_frontier = evolve._soft_frontier_leaf_ids(
            universe,
            visited_leaf_ids=["leaf-a"],
            seed=seed,
            frontier_size=2,
        )
        outcomes = {
            "pre_iteration_001": {
                "candidate_status": "champion",
                "outcome": "positive",
                "global_delta": 0.25,
                "changed_leaf_ids": ["leaf-a"],
                "h0_fingerprint": "same-h0",
            },
            "pre_iteration_002": {
                "candidate_status": "rolled_back",
                "outcome": "neutral",
                "global_delta": 0.0,
                "changed_leaf_ids": ["leaf-b"],
                "h0_fingerprint": "same-h0",
            },
        }
        payload = {
            "schema_version": 4,
            "selection": {
                "qualified_leaf_ids": ["leaf-a"],
                "permanently_locked_leaf_ids": [],
                "pre_iteration_outcomes": outcomes,
                "criteria": {
                    "selection_strategy": "free_diff_attribution",
                    "attribution_method": "post_hoc_atomic_diff",
                    "paired_global_delta": "> 0",
                    "probe_harness_retained": False,
                    "pre_iterations": 2,
                    "max_modifications_per_leaf": 3,
                    "execution_mode": "serial",
                    "worker_concurrency": 1,
                    "validated_outcomes_visit_cap": True,
                    "full_leaf_coverage_required": True,
                    "frontier_is_write_boundary": False,
                    "soft_frontier_size": 2,
                    "random_seed": seed,
                },
            },
            "coverage": {
                "pre_iterations_completed": 2,
                "untested_pre_iteration_ids": [],
                "selection_visit_counts": {"leaf-a": 1, "leaf-b": 1},
                "touched_leaf_ids": ["leaf-a", "leaf-b"],
                "untouched_leaf_ids": [],
                "visit_capped_leaf_ids": [],
                "leaf_universe_count": 2,
                "leaf_universe_ids": sorted(universe),
            },
            "workers": [
                {
                    "pre_iteration": 1,
                    "blocked_leaf_ids_at_launch": [],
                    "editable_leaf_ids_at_launch": sorted(universe),
                    "soft_frontier_leaf_ids_at_launch": first_frontier,
                },
                {
                    "pre_iteration": 2,
                    "blocked_leaf_ids_at_launch": [],
                    "editable_leaf_ids_at_launch": sorted(universe),
                    "soft_frontier_leaf_ids_at_launch": second_frontier,
                },
            ],
        }

        evolve._validate_parallel_selection_artifact(payload)


    def test_free_selection_summary_uses_group_attribution_and_lock_override(self):
        records = []
        for iteration in range(1, 21):
            if iteration == 1:
                outcome = {
                    "candidate_status": "champion",
                    "outcome": "positive",
                    "global_delta": 0.2,
                    "changed_leaf_ids": ["leaf-a", "leaf-b"],
                }
            elif iteration == 2:
                outcome = {
                    "candidate_status": "rolled_back",
                    "outcome": "hard_error",
                    "global_delta": -0.2,
                    "changed_leaf_ids": ["leaf-b", "leaf-c"],
                }
            else:
                outcome = {
                    "candidate_status": "none",
                    "outcome": "no_change",
                    "global_delta": None,
                    "changed_leaf_ids": [],
                }
            outcome["h0_fingerprint"] = "same-h0"
            records.append(
                {"pre_iteration": iteration, "outcome": outcome}
            )

        qualified, locked, outcomes = evolve._free_selection_summary(records)
        self.assertEqual(qualified, ["leaf-a"])
        self.assertEqual(locked, ["leaf-b", "leaf-c"])
        payload = {
            "selection": {
                "qualified_leaf_ids": qualified,
                "permanently_locked_leaf_ids": locked,
                "pre_iteration_outcomes": outcomes,
                "criteria": {
                    "selection_strategy": "free_diff_attribution",
                    "attribution_method": "post_hoc_atomic_diff",
                    "paired_global_delta": "> 0",
                    "probe_harness_retained": False,
                    "pre_iterations": 20,
                    "max_modifications_per_leaf": 3,
                    "execution_mode": "serial",
                    "worker_concurrency": 1,
                },
            },
            "coverage": {
                "pre_iterations_completed": 20,
                "untested_pre_iteration_ids": [],
                "selection_visit_counts": {"leaf-a": 1, "leaf-b": 1},
                "touched_leaf_ids": ["leaf-a", "leaf-b", "leaf-c"],
                "visit_capped_leaf_ids": [],
            },
            "workers": [
                {
                    "pre_iteration": iteration,
                    "blocked_leaf_ids_at_launch": (
                        [] if iteration <= 2 else ["leaf-b", "leaf-c"]
                    ),
                }
                for iteration in range(1, 21)
            ],
        }
        evolve._validate_parallel_selection_artifact(payload)

    def test_free_selection_artifact_keeps_legacy_parallel_replay_compatible(self):
        outcomes = {
            "pre_iteration_001": {
                "candidate_status": "champion",
                "outcome": "positive",
                "global_delta": 0.2,
                "changed_leaf_ids": ["leaf-a"],
                "h0_fingerprint": "same-h0",
            },
            **{
                f"pre_iteration_{iteration:03d}": {
                    "candidate_status": "none",
                    "outcome": "no_change",
                    "global_delta": None,
                    "changed_leaf_ids": [],
                    "h0_fingerprint": "same-h0",
                }
                for iteration in range(2, 5)
            },
        }
        payload = {
            "selection": {
                "qualified_leaf_ids": ["leaf-a"],
                "permanently_locked_leaf_ids": [],
                "pre_iteration_outcomes": outcomes,
                "criteria": {
                    "selection_strategy": "free_diff_attribution",
                    "attribution_method": "post_hoc_atomic_diff",
                    "paired_global_delta": "> 0",
                    "probe_harness_retained": False,
                    "pre_iterations": 4,
                    "max_modifications_per_leaf": 3,
                    "parallel_pre_iterations": 4,
                },
            },
            "coverage": {
                "pre_iterations_completed": 4,
                "untested_pre_iteration_ids": [],
                "selection_visit_counts": {"leaf-a": 1},
                "touched_leaf_ids": ["leaf-a"],
                "visit_capped_leaf_ids": [],
            },
            "workers": [
                {
                    "pre_iteration": iteration,
                    "blocked_leaf_ids_at_launch": [],
                }
                for iteration in range(1, 5)
            ],
        }

        evolve._validate_parallel_selection_artifact(payload)

    def test_free_selection_progress_retires_after_three_paired_modifications(self):
        records = [
            {
                "pre_iteration": 1,
                "outcome": {
                    "outcome": "positive",
                    "changed_leaf_ids": ["leaf-a", "leaf-b"],
                },
            },
            {
                "pre_iteration": 2,
                "outcome": {
                    "outcome": "negative",
                    "changed_leaf_ids": ["leaf-a"],
                },
            },
            {
                "pre_iteration": 3,
                "outcome": {
                    "outcome": "neutral",
                    "changed_leaf_ids": ["leaf-a"],
                },
            },
            {
                "pre_iteration": 4,
                "outcome": {
                    "outcome": "hard_error",
                    "changed_leaf_ids": ["leaf-c"],
                },
            },
            {
                "pre_iteration": 5,
                "outcome": {
                    "outcome": "neutral",
                    "changed_leaf_ids": ["leaf-b"],
                },
            },
            {
                "pre_iteration": 6,
                "outcome": {
                    "outcome": "retired_region_rejected",
                    "changed_leaf_ids": ["leaf-d"],
                },
            },
        ]

        progress = evolve._free_selection_progress(
            records, max_modifications_per_leaf=3
        )

        self.assertEqual(
            progress["visit_counts"], {"leaf-a": 3, "leaf-b": 2, "leaf-c": 1}
        )
        self.assertEqual(progress["visit_capped_leaf_ids"], ["leaf-a"])
        self.assertEqual(
            progress["permanently_locked_leaf_ids"], ["leaf-c"]
        )
        self.assertEqual(progress["blocked_leaf_ids"], ["leaf-a", "leaf-c"])
        self.assertEqual(
            progress["visited_leaf_ids"], ["leaf-a", "leaf-b", "leaf-c"]
        )

    def test_free_selection_starts_preselected_b0_leaves_retired(self):
        records = [
            {
                "pre_iteration": 1,
                "outcome": {
                    "outcome": "neutral",
                    "changed_leaf_ids": ["leaf-a"],
                },
            }
        ]

        progress = evolve._free_selection_progress(
            records,
            max_modifications_per_leaf=3,
            preselected_retired_leaf_ids=["system-leaf"],
        )
        qualified, locked, _ = evolve._free_selection_summary(
            records,
            prequalified_leaf_ids=["system-leaf"],
        )

        self.assertEqual(
            progress["visit_counts"], {"leaf-a": 1, "system-leaf": 3}
        )
        self.assertEqual(progress["blocked_leaf_ids"], ["system-leaf"])
        self.assertEqual(progress["visited_leaf_ids"], ["leaf-a", "system-leaf"])
        self.assertEqual(qualified, ["leaf-a", "system-leaf"])
        self.assertEqual(locked, [])

    def test_free_selection_artifact_allows_early_stop_after_full_visit(self):
        outcomes = {
            "pre_iteration_001": {
                "candidate_status": "champion",
                "outcome": "positive",
                "global_delta": 0.2,
                "changed_leaf_ids": ["leaf-a"],
                "h0_fingerprint": "same-h0",
            },
            "pre_iteration_002": {
                "candidate_status": "rolled_back",
                "outcome": "negative",
                "global_delta": -0.2,
                "changed_leaf_ids": ["leaf-b"],
                "h0_fingerprint": "same-h0",
            },
            "pre_iteration_003": {
                "candidate_status": "rolled_back",
                "outcome": "neutral",
                "global_delta": 0.0,
                "changed_leaf_ids": ["leaf-c"],
                "h0_fingerprint": "same-h0",
            },
            "pre_iteration_004": {
                "candidate_status": "none",
                "outcome": "no_change",
                "global_delta": None,
                "changed_leaf_ids": [],
                "h0_fingerprint": "same-h0",
            },
        }
        payload = {
            "selection": {
                "qualified_leaf_ids": ["leaf-a"],
                "permanently_locked_leaf_ids": [],
                "pre_iteration_outcomes": outcomes,
                "criteria": {
                    "selection_strategy": "free_diff_attribution",
                    "attribution_method": "post_hoc_atomic_diff",
                    "paired_global_delta": "> 0",
                    "probe_harness_retained": False,
                    "pre_iterations": 20,
                    "max_modifications_per_leaf": 3,
                    "execution_mode": "serial",
                    "worker_concurrency": 1,
                },
            },
            "coverage": {
                "pre_iterations_completed": 4,
                "untested_pre_iteration_ids": [],
                "skipped_pre_iteration_ids": list(range(5, 21)),
                "early_terminated": True,
                "early_termination_reason": "all_leaves_visited",
                "selection_visit_counts": {"leaf-a": 1, "leaf-b": 1},
                "touched_leaf_ids": ["leaf-a", "leaf-b", "leaf-c"],
                "untouched_leaf_ids": [],
                "visit_capped_leaf_ids": [],
            },
            "workers": [
                {
                    "pre_iteration": iteration,
                    "blocked_leaf_ids_at_launch": [],
                }
                for iteration in range(1, 5)
            ],
        }

        evolve._validate_parallel_selection_artifact(payload)

    def test_free_selection_runtime_rejects_controller_retired_region(self):
        config_path = (
            self.project_root
            / "configs/seams.yaml"
        )
        config = evolve.load_config(str(config_path))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snapshot = root / "runs/iteration_001/input/workspace"
            snapshot.mkdir(parents=True)
            (snapshot / "systemprompt.md").write_text(
                "# Rules\n\n- Keep the baseline.\n", encoding="utf-8"
            )
            workspace = root / "workspace"
            shutil.copytree(snapshot, workspace)
            schema = build_fixed_leaf_schema(snapshot)
            blocked = sorted(
                leaf_id
                for leaf_id, leaf in schema.items()
                if leaf.mutability.value == "evolvable"
            )
            self.assertTrue(blocked)
            worker = evolve._free_selection_worker_config(
                config,
                pre_iteration=5,
                probe_task_count=5,
                worker_name="probe-worker",
                blocked_leaf_ids=blocked,
            )
            (workspace / "systemprompt.md").write_text(
                "# Rules\n\n- Keep the changed candidate.\n", encoding="utf-8"
            )
            runtime = AtomicEvolutionRuntime(worker, root)
            registration = runtime.register_produced_candidate(
                iteration=1,
                stats={
                    "pass_rate": 0.2,
                    "task_results": {"task-a": "pass", "task-b": "fail"},
                    "n_exception": 0,
                },
                snapshot_dir=snapshot,
                workspace_dir=workspace,
            )

            self.assertTrue(registration.restored)
            self.assertIn(
                "Free-selection eligibility rejected", registration.reason
            )
            self.assertEqual(
                (workspace / "systemprompt.md").read_text(encoding="utf-8"),
                (snapshot / "systemprompt.md").read_text(encoding="utf-8"),
            )

    def test_free_selection_soft_frontier_does_not_restrict_actual_diff(self):
        config_path = (
            self.project_root
            / "configs/seams.yaml"
        )
        config = evolve.load_config(str(config_path))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_dir = root / "runs/iteration_001/input"
            snapshot = input_dir / "workspace"
            workspace = root / "workspace"
            snapshot.mkdir(parents=True)
            snapshot.joinpath("code_agent.yaml").write_text(
                "type: nexau\n"
                "system_prompt: systemprompt.md\n"
                "tools: []\n",
                encoding="utf-8",
            )
            snapshot.joinpath("systemprompt.md").write_text(
                "baseline\n", encoding="utf-8"
            )
            shutil.copytree(snapshot, workspace)
            workspace.joinpath("code_agent.yaml").write_text(
                "type: nexau\n"
                "system_prompt: systemprompt.md\n"
                "tools:\n"
                "  - name: run_shell_command\n",
                encoding="utf-8",
            )
            schema = build_fixed_leaf_schema(snapshot)
            worker = evolve._free_selection_worker_config(
                config,
                pre_iteration=1,
                probe_task_count=4,
                worker_name="probe-worker",
                leaf_schema=schema,
                soft_frontier_leaf_ids=[
                    "system_rules:code_agent.yaml#$.system_prompt"
                ],
            )
            runtime = AtomicEvolutionRuntime(worker, root)
            runtime.index_snapshot(input_dir, snapshot, iteration=1)
            runtime.controller.bootstrap_champion(1, {"pass_rate": 0.0})

            registration = runtime.register_produced_candidate(
                iteration=1,
                stats={"pass_rate": 0.0, "task_results": {}},
                snapshot_dir=snapshot,
                workspace_dir=workspace,
            )

            self.assertFalse(registration.restored)
            self.assertEqual(registration.status, "challenger")
            self.assertEqual(
                registration.leaf_ids,
                ["system_rules:code_agent.yaml#$.tools"],
            )

    def test_free_selection_worker_maps_total_candidate_crash_to_hard_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            worker = Path(tmp) / "worker"
            input_workspace = worker / "runs/iteration_001/input/workspace"
            validation_dir = worker / "runs/iteration_001/validation"
            input_workspace.mkdir(parents=True)
            validation_dir.mkdir(parents=True)
            (input_workspace / "systemprompt.md").write_text(
                "baseline", encoding="utf-8"
            )
            task_results = {f"task-{index}": "fail" for index in range(5)}
            candidate = {
                "candidate_id": "candidate-1",
                "source_iteration": 1,
                "status": "rolled_back",
                "leaf_ids": ["middleware:a", "skills:b"],
                "baseline_pass_rate": 0.2,
                "baseline_exception_count": 0,
                "baseline_task_results": task_results,
                "observations": [
                    {
                        "global_delta": -0.2,
                        "pass_rate": 0.0,
                        "exception_count": 5,
                        "harness_load_failure": False,
                    }
                ],
            }
            (worker / "evolution_control.json").write_text(
                json.dumps({"candidates": {"candidate-1": candidate}}),
                encoding="utf-8",
            )
            (worker / "task_schedule.json").write_text(
                json.dumps(
                    {
                        "reservations": {
                            "1": {
                                "task_ids": list(task_results),
                                "formal_iteration": 0,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            (worker / "token_usage_summary.json").write_text(
                json.dumps({"totals": {"total_tokens": 123}}),
                encoding="utf-8",
            )
            (validation_dir / "result.json").write_text(
                json.dumps(
                    {
                        "baseline_stats": {
                            "pass_rate": 0.2,
                            "n_exception": 0,
                            "n_total": 5,
                        },
                        "validation_stats": {
                            "pass_rate": 0.0,
                            "n_exception": 5,
                            "n_total": 5,
                        },
                    }
                ),
                encoding="utf-8",
            )

            outcome = evolve._free_selection_worker_outcome(
                worker,
                pre_iteration=3,
                evolvable_leaf_ids={"middleware:a", "skills:b"},
            )

            self.assertEqual(outcome["outcome"], "hard_error")
            self.assertTrue(outcome["candidate_crashed"])
            self.assertEqual(
                outcome["changed_leaf_ids"], ["middleware:a", "skills:b"]
            )
            self.assertEqual(outcome["token_totals"]["total_tokens"], 123)

    def test_free_selection_worker_does_not_reclassify_retired_rejection_as_hard(self):
        with tempfile.TemporaryDirectory() as tmp:
            worker = Path(tmp) / "worker"
            input_workspace = worker / "runs/iteration_001/input/workspace"
            input_workspace.mkdir(parents=True)
            (input_workspace / "systemprompt.md").write_text(
                "baseline", encoding="utf-8"
            )
            candidate = {
                "candidate_id": "candidate-1",
                "source_iteration": 1,
                "status": "rolled_back",
                "leaf_ids": ["leaf-a", "leaf-b"],
                "baseline_pass_rate": 0.2,
                "baseline_exception_count": 0,
                "baseline_task_results": {"task-a": "pass"},
                "observations": [],
                "rejection_reason": (
                    "Free-selection eligibility rejected a change set containing "
                    "previously retired regions: leaf-a"
                ),
            }
            (worker / "evolution_control.json").write_text(
                json.dumps({"candidates": {"candidate-1": candidate}}),
                encoding="utf-8",
            )
            (worker / "task_schedule.json").write_text(
                json.dumps(
                    {
                        "reservations": {
                            "1": {
                                "task_ids": ["task-a"],
                                "formal_iteration": 0,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            (worker / "token_usage_summary.json").write_text(
                json.dumps({"totals": {"total_tokens": 10}}),
                encoding="utf-8",
            )

            outcome = evolve._free_selection_worker_outcome(
                worker,
                pre_iteration=4,
                evolvable_leaf_ids={"leaf-a", "leaf-b"},
            )

            self.assertEqual(outcome["outcome"], "retired_region_rejected")
            self.assertTrue(outcome["retired_region_rejected"])
            self.assertFalse(outcome["invalid_modification"])

    def test_parallel_selection_parent_uses_worker_fixed_schema_units(self):
        leaves = build_fixed_leaf_schema(
            self.project_root / "agents/code_agent_simple"
        )
        unit_ids = {
            unit.unit_id
            for unit in build_probe_units(leaves, seed="20260813")
        }
        self.assertIn("probe_unit:tool_creation", unit_ids)
        self.assertNotIn(
            "probe_unit:leaf:system_rules:code_agent.yaml#$.tools",
            unit_ids,
        )

    def test_parallel_selection_summary_is_strict_and_locks_invalid_units(self):
        records = [
            {
                "probe_unit_id": "positive",
                "member_leaf_ids": ["leaf-positive"],
                "selection": {
                    "probe_unit_outcomes": {
                        "positive": {
                            "status": "champion",
                            "outcome": "positive",
                            "global_delta": 0.25,
                            "member_leaf_ids": ["leaf-positive"],
                        }
                    }
                },
            },
            {
                "probe_unit_id": "neutral",
                "member_leaf_ids": ["leaf-neutral"],
                "selection": {
                    "probe_unit_outcomes": {
                        "neutral": {
                            "status": "champion",
                            "outcome": "positive",
                            "global_delta": 0.0,
                            "member_leaf_ids": ["leaf-neutral"],
                        }
                    }
                },
            },
            {
                "probe_unit_id": "invalid",
                "member_leaf_ids": ["leaf-invalid"],
                "selection": {
                    "probe_unit_outcomes": {
                        "invalid": {
                            "status": "rejected",
                            "outcome": "invalid",
                            "global_delta": None,
                            "member_leaf_ids": ["leaf-invalid"],
                        }
                    }
                },
            },
        ]

        qualified, permanently_locked, outcomes = (
            evolve._strict_parallel_selection_summary(records)
        )

        self.assertEqual(qualified, ["leaf-positive"])
        self.assertEqual(permanently_locked, ["leaf-invalid"])
        self.assertEqual(set(outcomes), {"positive", "neutral", "invalid"})

    def test_parallel_selection_artifact_rejects_zero_delta_qualification(self):
        payload = {
            "selection": {
                "qualified_leaf_ids": ["leaf-neutral"],
                "permanently_locked_leaf_ids": [],
                "criteria": {"paired_global_delta": "> 0"},
                "probe_unit_outcomes": {
                    "neutral": {
                        "status": "champion",
                        "outcome": "positive",
                        "global_delta": 0.0,
                        "member_leaf_ids": ["leaf-neutral"],
                    }
                },
            },
            "coverage": {
                "tested_probe_unit_ids": ["neutral"],
                "untested_probe_unit_ids": [],
                "untested_leaf_ids": [],
            },
        }

        with self.assertRaisesRegex(RuntimeError, "non-positive"):
            evolve._validate_parallel_selection_artifact(payload)

    def test_parallel_selection_artifact_accepts_strict_complete_result(self):
        payload = {
            "selection": {
                "qualified_leaf_ids": ["leaf-positive"],
                "permanently_locked_leaf_ids": ["leaf-invalid"],
                "criteria": {"paired_global_delta": "> 0"},
                "probe_unit_outcomes": {
                    "positive": {
                        "status": "champion",
                        "outcome": "positive",
                        "global_delta": 0.25,
                        "member_leaf_ids": ["leaf-positive"],
                    },
                    "invalid": {
                        "status": "rejected",
                        "outcome": "hard_error",
                        "global_delta": None,
                        "member_leaf_ids": ["leaf-invalid"],
                    },
                },
            },
            "coverage": {
                "tested_probe_unit_ids": ["positive", "invalid"],
                "untested_probe_unit_ids": [],
                "untested_leaf_ids": [],
            },
        }

        evolve._validate_parallel_selection_artifact(payload)

    def test_pinned_manifest_contains_every_remote_task_once(self):
        manifest = load_task_manifest(
            self.project_root
            / "configs/terminal_bench/task-manifest-v2-1-cyclic-89.yaml"
        )
        task_ids = [task.id for task in manifest.partitions["stream"]]

        self.assertEqual(manifest.dataset, "terminal-bench-2-1")
        self.assertEqual(len(task_ids), 89)
        self.assertEqual(len(set(task_ids)), 89)

    def test_cyclic_scheduler_always_emits_twenty_tasks(self):
        config = evolve.load_config(str(self.formal_path))
        schedule = config["evaluation"]["harbor"]["task_schedule"]
        with tempfile.TemporaryDirectory() as tmp:
            scheduler = TaskBatchScheduler(
                Path(tmp), schedule, project_dir=self.project_root
            )
            baseline_stats = {
                "pass_rate": 0.4,
                "n_exception": 0,
                "task_results": {},
            }
            for iteration in range(1, 31):
                reservation = scheduler.reserve(
                    iteration, active_candidate=False
                )
                self.assertEqual(len(reservation.tasks), 20)
                scheduler.mark_completed(reservation, Path(tmp), baseline_stats)
                if iteration == 1:
                    self.assertEqual(reservation.role, "probation_baseline")
                    scheduler.record_probation_baseline(
                        reservation,
                        baseline_stats,
                        source="initial_champion",
                    )
                else:
                    self.assertEqual(reservation.role, "stream")

            self.assertEqual(scheduler.state["stream_epoch"], 6)
            self.assertEqual(scheduler.state["stream_cursor"], 66)

    def test_harbor_role_lifecycle_is_inferred_without_extra_iteration(self):
        config = {"evaluation": {"backend": "harbor"}}
        dynamic = SimpleNamespace(
            enabled=True,
            state={"initialized": False},
        )
        controller = SimpleNamespace(
            state=SimpleNamespace(active_candidate_id=None)
        )
        runtime = SimpleNamespace(
            dynamic_boundary=dynamic,
            controller=controller,
        )

        self.assertEqual(
            evolve.resolve_iteration_evaluation_role(config, runtime, None),
            "stream",
        )
        dynamic.state["initialized"] = True
        self.assertEqual(
            evolve.resolve_iteration_evaluation_role(config, runtime, None),
            "stream",
        )
        controller.state.active_candidate_id = "candidate-1"
        self.assertEqual(
            evolve.resolve_iteration_evaluation_role(config, runtime, None),
            "probation",
        )

    def test_tool_creation_probe_query_requires_the_full_dependency_unit(self):
        query = evolve.build_evolution_query(
            iteration=1,
            stats={
                "pass_rate": 0.0,
                "n_pass": 0,
                "n_fail": 2,
                "n_exception": 0,
                "n_total": 2,
                "exception_types": {},
                "task_results": {},
            },
            job_dir=Path("job"),
            iteration_dir=Path("runs/iteration_001"),
            prev_stats=None,
            diff=None,
            stability=None,
            best_ever=None,
            scores_trend=None,
            modification_boundary={
                "phase": "boundary_selection",
                "boundary_frozen": False,
                "selection_probe_task_count": 2,
                "active_probe_unit": {
                    "unit_id": "probe_unit:tool_creation",
                    "primary_leaf_id": "create:tool_implementations",
                    "member_leaf_ids": [
                        "create:tool_descriptions",
                        "create:tool_implementations",
                        "system_rules:code_agent.yaml#$.tools",
                    ],
                    "require_all_members": True,
                },
                "exploration_coverage": {},
                "active": [],
                "probationary": [],
                "frozen": [],
            },
        )

        self.assertIn("2-task micro-probe", query)
        self.assertIn("must change every member", query)
        self.assertIn("create:tool_descriptions", query)
        self.assertIn("system_rules:code_agent.yaml#$.tools", query)


if __name__ == "__main__":
    unittest.main()
