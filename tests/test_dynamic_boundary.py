import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

from evolution_strategies import (
    AtomicEvolutionRuntime,
    DynamicBoundaryController,
    build_fixed_leaf_schema,
    build_probe_units,
    restore_dynamic_boundary_state,
)
from evolution_strategies.leaves import LeafMutability, index_workspace
from evolution_strategies.stability import (
    CandidateObservation,
    CandidateRecord,
    CandidateStatus,
)


def boundary_config(**overrides):
    dynamic = {
        "enabled": True,
        "update_interval_stream_batches": 2,
        "max_expand_per_update": 2,
        "inactivity_penalty_updates": 2,
        "contract_score_threshold": 0,
        "max_contract_per_update": 2,
        "cooldown_updates": 1,
        "crash_penalty": 2,
        "seed": {
            "include_long_term_memory": True,
            "include_memory_policies": True,
            "include_conservative_tool_guidance": True,
            "leaf_ids": [],
            "patterns": [],
        },
    }
    dynamic.update(overrides)
    return {
        "evolution_strategy": {"type": "full"},
        "evolution_control": {
            "enabled": True,
            "dynamic_boundary": dynamic,
            "stability": {
                "enabled": True,
                "probation_windows": 1,
                "max_leaf_changes": None,
                "require_leaf_targets": True,
                "auto_rollback": True,
            },
        },
    }


def write_harness(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    root.joinpath("LongTermMEMORY.md").write_text(
        "# Memory\n\n<!-- che-leaf: long_term_memory.playbook -->\n"
        "Keep reusable lessons.\n<!-- /che-leaf -->\n",
        encoding="utf-8",
    )
    root.joinpath("ShortTermMEMORY.md").write_text(
        "# Memory strategy\n\n"
        "<!-- che-leaf: short_term_memory.write_policy -->\n"
        "Remember important facts.\n<!-- /che-leaf -->\n\n"
        "<!-- che-leaf: short_term_memory.recall_policy -->\n"
        "Recall before acting.\n<!-- /che-leaf -->\n",
        encoding="utf-8",
    )
    root.joinpath("systemprompt.md").write_text(
        "<!-- che-leaf: system_rule.frozen -->\n"
        "Verify before finishing.\n<!-- /che-leaf -->\n",
        encoding="utf-8",
    )
    descriptions = root / "tool_descriptions"
    descriptions.mkdir()
    descriptions.joinpath("run.tool.yaml").write_text(
        "type: tool\nname: run\n"
        "# che-leaf: tool.run.description\n"
        "description: Run one safe action.\n"
        "# /che-leaf\n"
        "input_schema:\n  type: object\n  additionalProperties: false\n",
        encoding="utf-8",
    )


def candidate(
    candidate_id: str,
    leaf_id: str,
    *,
    status: CandidateStatus,
    delta: float,
    exception_count: int = 0,
) -> CandidateRecord:
    return CandidateRecord(
        candidate_id=candidate_id,
        source_iteration=1,
        baseline_iteration=1,
        baseline_pass_rate=0.5,
        baseline_task_results={"task-a": "pass", "task-b": "fail"},
        baseline_exception_count=0,
        change_ids=["change-1"],
        leaf_ids=[leaf_id],
        failure_patterns=["pattern"],
        status=status,
        observations=[
            CandidateObservation(
                iteration=1,
                pass_rate=0.5 + delta,
                global_delta=delta,
                fixed_tasks=[],
                regressed_tasks=[],
                passed_gate=status == CandidateStatus.CHAMPION,
                reason="paired validation",
                exception_count=exception_count,
            )
        ],
    )


class DynamicBoundaryTests(unittest.TestCase):
    def test_selected_probe_task_count_is_validated(self):
        controller = DynamicBoundaryController(
            boundary_config(
                initial_boundary={
                    "mode": "selected",
                    "selection": {
                        "exploration_target_fraction": 1.0,
                        "probe_task_count": 2,
                    },
                }
            ),
            Path("unused-probe-count"),
        )
        self.assertEqual(controller.policy.selection_probe_task_count, 2)

        with self.assertRaisesRegex(ValueError, "probe_task_count"):
            DynamicBoundaryController(
                boundary_config(
                    initial_boundary={
                        "mode": "selected",
                        "selection": {
                            "exploration_target_fraction": 1.0,
                            "probe_task_count": 0,
                        },
                    }
                ),
                Path("unused-invalid-probe-count"),
            )

    def test_selected_tool_creation_probe_activates_dependency_closed_unit(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            workspace = exp_dir / "workspace"
            workspace.mkdir()
            workspace.joinpath("code_agent.yaml").write_text(
                "type: nexau\ntools: []\n", encoding="utf-8"
            )
            leaves = build_fixed_leaf_schema(workspace)
            controller = DynamicBoundaryController(
                boundary_config(
                    initial_boundary={
                        "mode": "selected",
                        "selection": {
                            "exploration_target_fraction": 1.0,
                            "exploration_frontier_size": 1,
                        },
                    },
                    seed={
                        "random_seed": "2",
                        "include_long_term_memory": False,
                        "include_memory_policies": False,
                        "include_conservative_tool_guidance": False,
                    },
                ),
                exp_dir,
            )

            controller.initialize_or_reconcile(leaves, iteration=1)

            self.assertEqual(
                controller.state["active_probe_unit_id"],
                "probe_unit:tool_creation",
            )
            self.assertEqual(
                controller.editable_leaf_ids,
                {
                    "create:tool_descriptions",
                    "create:tool_implementations",
                    "system_rules:code_agent.yaml#$.tools",
                },
            )
            context = controller.query_context(leaves)
            self.assertEqual(context["selection_probe_task_count"], 20)
            self.assertEqual(
                context["active_probe_unit"],
                {
                    "unit_id": "probe_unit:tool_creation",
                    "primary_leaf_id": "create:tool_implementations",
                    "member_leaf_ids": [
                        "create:tool_descriptions",
                        "create:tool_implementations",
                        "system_rules:code_agent.yaml#$.tools",
                    ],
                    "require_all_members": True,
                },
            )

    def test_random_tool_creation_seed_receives_dependency_closure(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            workspace = exp_dir / "workspace"
            workspace.mkdir()
            workspace.joinpath("code_agent.yaml").write_text(
                "type: nexau\ntools: []\n", encoding="utf-8"
            )
            leaves = build_fixed_leaf_schema(workspace)
            controller = DynamicBoundaryController(
                boundary_config(
                    initial_boundary={"mode": "random"},
                    seed={
                        "leaf_ids": ["create:tool_implementations"],
                        "include_long_term_memory": False,
                        "include_memory_policies": False,
                        "include_conservative_tool_guidance": False,
                    },
                ),
                exp_dir,
            )

            controller.initialize_or_reconcile(leaves, iteration=1)

            self.assertEqual(
                controller.editable_leaf_ids,
                {
                    "create:tool_descriptions",
                    "create:tool_implementations",
                    "system_rules:code_agent.yaml#$.tools",
                },
            )

    def test_dynamic_tool_creation_admission_counts_dependency_closure_as_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            workspace = exp_dir / "workspace"
            workspace.mkdir()
            workspace.joinpath("code_agent.yaml").write_text(
                "type: nexau\ntools: []\n", encoding="utf-8"
            )
            leaves = build_fixed_leaf_schema(workspace)
            controller = DynamicBoundaryController(
                boundary_config(
                    max_expand_per_update=1,
                    initial_boundary={"mode": "random"},
                    seed={
                        "leaf_ids": [
                            "system_rules:code_agent.yaml#$.tools"
                        ],
                        "include_long_term_memory": False,
                        "include_memory_policies": False,
                        "include_conservative_tool_guidance": False,
                    },
                ),
                exp_dir,
            )
            controller.initialize_or_reconcile(leaves, iteration=1)

            controller.admit_agent_expansion_leaves(
                iteration=1,
                leaf_ids=["create:tool_implementations"],
                reason="Create one runnable tool",
                leaves=leaves,
                evaluation_role="stream",
            )

            self.assertEqual(
                controller.editable_leaf_ids,
                {
                    "create:tool_descriptions",
                    "create:tool_implementations",
                    "system_rules:code_agent.yaml#$.tools",
                },
            )

    def test_tool_creation_dependency_closure_contracts_as_one_unit(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            workspace = exp_dir / "workspace"
            workspace.mkdir()
            workspace.joinpath("code_agent.yaml").write_text(
                "type: nexau\ntools: []\n", encoding="utf-8"
            )
            leaves = build_fixed_leaf_schema(workspace)
            controller = DynamicBoundaryController(
                boundary_config(
                    update_interval_stream_batches=1,
                    inactivity_penalty_updates=100,
                    max_contract_per_update=1,
                    initial_boundary={"mode": "random"},
                    seed={
                        "leaf_ids": ["create:tool_implementations"],
                        "include_long_term_memory": False,
                        "include_memory_policies": False,
                        "include_conservative_tool_guidance": False,
                    },
                ),
                exp_dir,
            )
            controller.initialize_or_reconcile(leaves, iteration=1)
            creation_unit = {
                "create:tool_descriptions",
                "create:tool_implementations",
                "system_rules:code_agent.yaml#$.tools",
            }
            for leaf_id in creation_unit:
                controller.state["evidence"][leaf_id][
                    "validated_outcome_score"
                ] = -1
                controller.state["evidence"][leaf_id]["score"] = -1

            controller.finalize_stream_batch(iteration=1, leaves=leaves)

            self.assertTrue(creation_unit.isdisjoint(controller.editable_leaf_ids))
            history = controller.state["history"][-1]
            self.assertEqual(set(history["contracted_leaf_ids"]), creation_unit)
            self.assertEqual(history["contracted_probe_unit_ids"], [
                "probe_unit:tool_creation"
            ])

    def test_selected_b0_exhaustively_probes_h0_and_keeps_only_positive_leaves(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            workspace = exp_dir / "workspace"
            write_harness(workspace)
            leaves = index_workspace(workspace)
            config = boundary_config(
                initial_boundary={
                    "mode": "selected",
                    "selection": {
                        "exploration_target_fraction": 1.0,
                        "exploration_frontier_size": 1,
                        "exploration_max_stream_batches": 20,
                    },
                },
                mode="dynamic",
                seed={
                    "random_seed": "selected-b0",
                    "include_long_term_memory": False,
                    "include_memory_policies": False,
                    "include_conservative_tool_guidance": False,
                },
            )
            controller = DynamicBoundaryController(config, exp_dir)
            controller.initialize_or_reconcile(leaves, iteration=1)
            exp_dir.joinpath("task_schedule.json").write_text(
                json.dumps(
                    {
                        "schedule_seed": "20260813",
                        "manifest_sha256": "manifest-sha",
                        "selection_cursor": 4,
                        "selection_epoch": 0,
                        "stream_cursor": 0,
                        "stream_epoch": 0,
                        "reservations": {
                            "1": {
                                "schedule_phase": "selection",
                                "formal_iteration": 0,
                                "cursor_before": 0,
                                "cursor_after": 2,
                                "task_ids": ["task-a", "task-b"],
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            universe = {
                leaf_id
                for leaf_id, leaf in leaves.items()
                if leaf.mutability == LeafMutability.EVOLVABLE
            }
            negative_leaf = sorted(universe)[0]
            iteration = 1
            while controller.selecting_initial_boundary:
                frontier = sorted(controller.editable_leaf_ids)
                self.assertEqual(len(frontier), 1)
                leaf_id = frontier[0]
                candidate_id = f"probe-{iteration}"
                status = (
                    CandidateStatus.REJECTED
                    if leaf_id == negative_leaf
                    else CandidateStatus.CHAMPION
                )
                delta = -0.05 if leaf_id == negative_leaf else 0.05
                controller.register_candidate(
                    candidate_id,
                    [leaf_id],
                    CandidateStatus.CHALLENGER,
                )
                controller.sync_candidate_outcomes(
                    {
                        candidate_id: candidate(
                            candidate_id,
                            leaf_id,
                            status=status,
                            delta=delta,
                        )
                    }
                )
                controller.finalize_stream_batch(
                    iteration=iteration,
                    leaves=leaves,
                )
                iteration += 1

            self.assertEqual(
                set(controller.state["exploration_tested_leaf_ids"]), universe
            )
            self.assertNotIn(negative_leaf, controller.editable_leaf_ids)
            self.assertEqual(controller.phase, "harness_evolution")
            self.assertFalse(controller.boundary_is_frozen)
            self.assertTrue(controller.should_run_boundary_review)
            self.assertEqual(controller.formal_iteration_for(iteration - 1), 0)
            controller.prepare_stream_batch(iteration=iteration, leaves=leaves)
            self.assertEqual(controller.formal_iteration_for(iteration), 1)
            artifact = json.loads(
                exp_dir.joinpath("initial_boundary_selection.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertFalse(
                artifact["selection"]["criteria"]["probe_harness_retained"]
            )
            self.assertEqual(
                artifact["selection"]["criteria"]["probe_task_count"], 20
            )
            self.assertEqual(
                set(artifact["selection"]["probe_unit_outcomes"]),
                set(controller.state["exploration_tested_probe_unit_ids"]),
            )
            self.assertEqual(
                artifact["coverage"]["tested_probe_unit_ids"],
                controller.state["exploration_tested_probe_unit_ids"],
            )
            self.assertEqual(
                artifact["task_schedule"],
                {
                    "schedule_seed": "20260813",
                    "manifest_sha256": "manifest-sha",
                    "selection_cursor": 4,
                    "selection_epoch": 0,
                    "formal_stream_cursor": 0,
                    "formal_stream_epoch": 0,
                    "selection_reservations": [
                        {
                            "physical_iteration": 1,
                            "cursor_before": 0,
                            "cursor_after": 2,
                            "task_ids": ["task-a", "task-b"],
                        }
                    ],
                },
            )
            self.assertEqual(
                set(artifact["selection"]["qualified_leaf_ids"]),
                universe - {negative_leaf},
            )

    def test_selected_b0_total_harness_error_permanently_locks_leaf(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            workspace = exp_dir / "workspace"
            write_harness(workspace)
            leaves = index_workspace(workspace)
            config = boundary_config(
                initial_boundary={
                    "mode": "selected",
                    "selection": {
                        "exploration_target_fraction": 1.0,
                        "exploration_frontier_size": 1,
                        "exploration_max_stream_batches": 20,
                    },
                },
                mode="dynamic",
            )
            controller = DynamicBoundaryController(config, exp_dir)
            controller.initialize_or_reconcile(leaves, iteration=1)
            leaf_id = next(iter(controller.editable_leaf_ids))
            controller.register_candidate(
                "crash-probe", [leaf_id], CandidateStatus.CHALLENGER
            )
            controller.sync_candidate_outcomes(
                {
                    "crash-probe": candidate(
                        "crash-probe",
                        leaf_id,
                        status=CandidateStatus.ROLLED_BACK,
                        delta=-0.5,
                        exception_count=2,
                    )
                }
            )

            self.assertIn(
                leaf_id, controller.state["permanently_locked_leaf_ids"]
            )
            self.assertEqual(
                controller.state["selection_outcomes"][leaf_id]["outcome"],
                "hard_error",
            )

    def test_selected_b0_excludes_tied_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            workspace = exp_dir / "workspace"
            write_harness(workspace)
            leaves = index_workspace(workspace)
            all_units = build_probe_units(leaves, seed="tie")
            unit = all_units[0]
            config = boundary_config(
                initial_boundary={
                    "mode": "selected",
                    "selection": {
                        "probe_unit_ids": [unit.unit_id],
                        "exploration_target_fraction": 1.0,
                    },
                },
                mode="dynamic",
                seed={"random_seed": "tie"},
            )
            config["_selection_probe_worker"] = True
            controller = DynamicBoundaryController(config, exp_dir)
            controller.initialize_or_reconcile(leaves, iteration=1)
            controller.register_candidate(
                "tie-probe", unit.member_leaf_ids, CandidateStatus.CHALLENGER
            )
            controller.sync_candidate_outcomes(
                {
                    "tie-probe": candidate(
                        "tie-probe",
                        unit.primary_leaf_id,
                        status=CandidateStatus.CHAMPION,
                        delta=0.0,
                    )
                }
            )
            controller.finalize_stream_batch(iteration=1, leaves=leaves)

            self.assertEqual(controller.phase, "harness_evolution")
            self.assertTrue(
                set(unit.member_leaf_ids).isdisjoint(controller.editable_leaf_ids)
            )
            artifact = json.loads(
                exp_dir.joinpath("initial_boundary_selection.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                artifact["selection"]["criteria"]["paired_global_delta"],
                "> 0",
            )
            self.assertEqual(
                artifact["selection"]["qualified_leaf_ids"], []
            )

    def test_selected_b0_invalid_modification_permanently_locks_leaf(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            workspace = exp_dir / "workspace"
            write_harness(workspace)
            leaves = index_workspace(workspace)
            unit = build_probe_units(leaves, seed="invalid")[0]
            config = boundary_config(
                initial_boundary={
                    "mode": "selected",
                    "selection": {
                        "probe_unit_ids": [unit.unit_id],
                        "exploration_target_fraction": 1.0,
                    },
                },
                mode="dynamic",
                seed={"random_seed": "invalid"},
            )
            config["_selection_probe_worker"] = True
            controller = DynamicBoundaryController(config, exp_dir)
            controller.initialize_or_reconcile(leaves, iteration=1)
            controller.register_candidate(
                "invalid-probe",
                unit.member_leaf_ids,
                CandidateStatus.CHALLENGER,
            )
            invalid = candidate(
                "invalid-probe",
                unit.primary_leaf_id,
                status=CandidateStatus.REJECTED,
                delta=0.0,
            )
            invalid.observations = []
            controller.sync_candidate_outcomes({"invalid-probe": invalid})
            controller.finalize_stream_batch(iteration=1, leaves=leaves)

            self.assertTrue(
                set(unit.member_leaf_ids).issubset(
                    controller.state["permanently_locked_leaf_ids"]
                )
            )
            self.assertEqual(
                controller.state["probe_unit_outcomes"][unit.unit_id]["outcome"],
                "hard_error",
            )

    def test_selected_no_candidate_is_hard_error_without_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            workspace = exp_dir / "workspace"
            write_harness(workspace)
            leaves = index_workspace(workspace)
            unit = build_probe_units(leaves, seed="no-op")[0]
            config = boundary_config(
                initial_boundary={
                    "mode": "selected",
                    "selection": {
                        "probe_unit_ids": [unit.unit_id],
                        "exploration_target_fraction": 1.0,
                    },
                },
                mode="dynamic",
                seed={"random_seed": "no-op"},
            )
            config["_selection_probe_worker"] = True
            controller = DynamicBoundaryController(config, exp_dir)
            controller.initialize_or_reconcile(leaves, iteration=1)
            controller.finalize_stream_batch(iteration=1, leaves=leaves)

            self.assertEqual(controller.phase, "harness_evolution")
            self.assertIn(
                unit.unit_id,
                controller.state["exploration_tested_probe_unit_ids"],
            )
            self.assertTrue(
                set(unit.member_leaf_ids).isdisjoint(controller.editable_leaf_ids)
            )
            self.assertTrue(
                set(unit.member_leaf_ids).issubset(
                    controller.state["permanently_locked_leaf_ids"]
                )
            )
            self.assertEqual(
                controller.state["probe_unit_outcomes"][unit.unit_id]["outcome"],
                "hard_error",
            )

    def test_selected_b0_without_positive_leaf_reports_selection_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            workspace = exp_dir / "workspace"
            write_harness(workspace)
            leaves = index_workspace(workspace)
            unit = build_probe_units(leaves, seed="no-positive")[0]
            config = boundary_config(
                initial_boundary={
                    "mode": "selected",
                    "selection": {
                        "probe_unit_ids": [unit.unit_id],
                        "exploration_target_fraction": 1.0,
                    },
                },
                mode="dynamic",
                seed={"random_seed": "no-positive"},
            )
            controller = DynamicBoundaryController(config, exp_dir)
            controller.initialize_or_reconcile(leaves, iteration=1)
            controller.register_candidate(
                "neutral-probe",
                unit.member_leaf_ids,
                CandidateStatus.CHALLENGER,
            )
            controller.sync_candidate_outcomes(
                {
                    "neutral-probe": candidate(
                        "neutral-probe",
                        unit.primary_leaf_id,
                        status=CandidateStatus.CHAMPION,
                        delta=0.0,
                    )
                }
            )

            with self.assertRaisesRegex(
                RuntimeError, "no leaf produced paired_global_delta > 0"
            ):
                controller.finalize_stream_batch(iteration=1, leaves=leaves)

    def test_random_b0_can_be_fixed_without_boundary_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            workspace = exp_dir / "workspace"
            write_harness(workspace)
            leaves = index_workspace(workspace)
            config = boundary_config(
                initial_boundary={"mode": "random"},
                mode="fixed",
                seed={
                    "fraction": 0.5,
                    "random_seed": "fixed-random",
                    "include_long_term_memory": False,
                    "include_memory_policies": False,
                    "include_conservative_tool_guidance": False,
                },
            )
            controller = DynamicBoundaryController(config, exp_dir)
            controller.initialize_or_reconcile(leaves, iteration=1)

            self.assertTrue(controller.boundary_is_frozen)
            self.assertFalse(controller.should_run_boundary_review)
            self.assertEqual(
                controller.editable_leaf_ids,
                set(controller.state["locked_leaf_ids"]),
            )
            controller.prepare_stream_batch(iteration=1, leaves=leaves)
            self.assertEqual(controller.formal_iteration_for(1), 1)
            resumed = DynamicBoundaryController(config, exp_dir)
            resumed.initialize_or_reconcile(leaves, iteration=2)
            self.assertTrue(resumed.boundary_is_frozen)
            self.assertEqual(resumed.editable_leaf_ids, controller.editable_leaf_ids)

    def test_replay_uses_exact_machine_selected_b0_for_fixed_and_dynamic_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "workspace"
            write_harness(workspace)
            leaves = index_workspace(workspace)
            selected = sorted(
                leaf_id
                for leaf_id, leaf in leaves.items()
                if leaf.mutability == LeafMutability.EVOLVABLE
            )[:2]
            artifact = root / "selection.json"
            artifact.write_text(
                json.dumps(
                    {
                        "selection": {
                            "qualified_leaf_ids": selected,
                            "criteria": {"probe_harness_retained": False},
                        },
                        "coverage": {"untested_leaf_ids": []},
                    }
                ),
                encoding="utf-8",
            )

            controllers = []
            for mode in ("fixed", "dynamic"):
                config = boundary_config(
                    initial_boundary={
                        "mode": "replay",
                        "replay_artifact": str(artifact),
                    },
                    mode=mode,
                )
                controller = DynamicBoundaryController(config, root / mode)
                controller.initialize_or_reconcile(leaves, iteration=1)
                controllers.append(controller)

            self.assertEqual(controllers[0].editable_leaf_ids, set(selected))
            self.assertEqual(controllers[1].editable_leaf_ids, set(selected))
            self.assertTrue(controllers[0].boundary_is_frozen)
            self.assertFalse(controllers[1].boundary_is_frozen)
            self.assertTrue(controllers[1].should_run_boundary_review)

    def test_replay_accepts_complete_free_diff_attribution_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "workspace"
            write_harness(workspace)
            leaves = index_workspace(workspace)
            selected = sorted(
                leaf_id
                for leaf_id, leaf in leaves.items()
                if leaf.mutability == LeafMutability.EVOLVABLE
            )[:2]
            artifact = root / "free-selection.json"
            outcomes = {
                f"pre_iteration_{iteration:03d}": {
                    "candidate_status": (
                        "champion" if iteration == 1 else "none"
                    ),
                    "outcome": "positive" if iteration == 1 else "no_change",
                    "global_delta": 0.2 if iteration == 1 else None,
                    "changed_leaf_ids": selected if iteration == 1 else [],
                    "h0_fingerprint": "same-h0",
                }
                for iteration in range(1, 21)
            }
            artifact.write_text(
                json.dumps(
                    {
                        "selection": {
                            "qualified_leaf_ids": selected,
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
                            "pre_iterations_completed": 20,
                            "untested_pre_iteration_ids": [],
                            "selection_visit_counts": {
                                leaf_id: 1 for leaf_id in selected
                            },
                            "touched_leaf_ids": selected,
                            "visit_capped_leaf_ids": [],
                            "untouched_leaf_ids": ["expected-under-budget"],
                        },
                        "workers": [
                            {
                                "pre_iteration": iteration,
                                "blocked_leaf_ids_at_launch": [],
                            }
                            for iteration in range(1, 21)
                        ],
                    }
                ),
                encoding="utf-8",
            )

            controller = DynamicBoundaryController(
                boundary_config(
                    initial_boundary={
                        "mode": "replay",
                        "replay_artifact": str(artifact),
                    },
                    mode="dynamic",
                ),
                root / "replay",
            )
            controller.initialize_or_reconcile(leaves, iteration=1)

            self.assertEqual(controller.editable_leaf_ids, set(selected))

    def test_selected_mode_rejects_partial_coverage_configuration(self):
        with self.assertRaisesRegex(ValueError, "full leaf coverage"):
            DynamicBoundaryController(
                boundary_config(
                    initial_boundary={
                        "mode": "selected",
                        "selection": {"exploration_target_fraction": 0.5},
                    }
                ),
                Path("unused"),
            )

    def test_legacy_configured_seed_is_model_independent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "workspace"
            write_harness(workspace)
            leaves = index_workspace(workspace)
            weak = DynamicBoundaryController(boundary_config(), root / "weak")
            strong = DynamicBoundaryController(boundary_config(), root / "strong")

            weak_boundary = weak.initialize_from_probation_baseline(
                leaves, iteration=1, score=0, total_score=10
            )
            strong_boundary = strong.initialize_from_probation_baseline(
                leaves, iteration=1, score=10, total_score=10
            )

            self.assertEqual(weak_boundary, strong_boundary)
            self.assertEqual(
                weak_boundary,
                {
                    "long_term_memory.playbook",
                    "short_term_memory.write_policy",
                    "short_term_memory.recall_policy",
                    "tool.run.description",
                },
            )

    def test_seeded_random_fraction_opens_half_without_using_baseline_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "workspace"
            write_harness(workspace)
            leaves = index_workspace(workspace)
            config = boundary_config(
                seed={
                    "fraction": 0.5,
                    "random_seed": "replicate-1",
                    "include_long_term_memory": False,
                    "include_memory_policies": False,
                    "include_conservative_tool_guidance": False,
                    "leaf_ids": [],
                    "patterns": [],
                },
            )
            weak = DynamicBoundaryController(config, root / "weak")
            strong = DynamicBoundaryController(config, root / "strong")

            weak_boundary = weak.initialize_from_probation_baseline(
                leaves, iteration=1, score=0, total_score=20
            )
            strong_boundary = strong.initialize_from_probation_baseline(
                leaves, iteration=1, score=20, total_score=20
            )

            evolvable_count = sum(
                leaf.mutability == LeafMutability.EVOLVABLE
                for leaf in leaves.values()
            )
            self.assertEqual(weak_boundary, strong_boundary)
            self.assertEqual(len(weak_boundary), math.ceil(evolvable_count * 0.5))
            self.assertEqual(
                weak.state["seed_initialization"],
                {
                    "mode": "seeded_random_fraction",
                    "requested_fraction": 0.5,
                    "universe_size": evolvable_count,
                    "sampled_size": len(weak_boundary),
                    "random_seed": "replicate-1",
                    "sampling_method": "sha256_rank_without_replacement_ceil",
                    "primary_leaf_ids": sorted(weak_boundary),
                    "effective_leaf_ids": sorted(weak_boundary),
                },
            )

    def test_leaf_schema_is_split_once_and_structural_guards_stay_hidden(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            first_input = exp_dir / "runs/iteration_001/input"
            first_workspace = first_input / "workspace"
            write_harness(first_workspace)
            runtime = AtomicEvolutionRuntime(boundary_config(), exp_dir)
            first = runtime.index_snapshot(first_input, first_workspace, iteration=1)
            schema_before = exp_dir.joinpath("atomic_leaf_schema.json").read_text(
                encoding="utf-8"
            )

            second_input = exp_dir / "runs/iteration_002/input"
            second_workspace = second_input / "workspace"
            shutil.copytree(first_workspace, second_workspace)
            second_workspace.joinpath("tool_descriptions/new.tool.yaml").write_text(
                "type: tool\nname: new\ndescription: New tool.\n", encoding="utf-8"
            )
            second = runtime.index_snapshot(second_input, second_workspace, iteration=2)
            public = json.loads(
                second_input.joinpath("atomic_leaves.json").read_text(encoding="utf-8")
            )

            self.assertEqual(
                schema_before,
                exp_dir.joinpath("atomic_leaf_schema.json").read_text(encoding="utf-8"),
            )
            self.assertEqual(set(first), set(second))
            self.assertTrue(public)
            self.assertTrue(
                all(
                    item["mutability"] == LeafMutability.EVOLVABLE.value
                    for item in public["leaves"]
                )
            )

    def test_boundary_review_is_the_only_expansion_and_respects_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            input_dir = exp_dir / "runs/iteration_001/input"
            workspace = input_dir / "workspace"
            write_harness(workspace)
            runtime = AtomicEvolutionRuntime(
                boundary_config(max_expand_per_update=2), exp_dir
            )
            leaves = runtime.index_snapshot(input_dir, workspace, iteration=1)

            events = runtime.admit_agent_boundary_expansion(
                iteration=1,
                input_dir=input_dir,
                leaves=leaves,
                leaf_ids=["system_rule.frozen", "create:middleware", "create:skills"],
                reason="two evidence-backed directions",
                evaluation_role="stream",
            )

            self.assertIn(
                "system_rule.frozen", runtime.dynamic_boundary.editable_leaf_ids
            )
            self.assertIn(
                "create:middleware", runtime.dynamic_boundary.editable_leaf_ids
            )
            self.assertNotIn(
                "create:skills", runtime.dynamic_boundary.editable_leaf_ids
            )
            self.assertTrue(
                any("above max_expand_per_update=2" in event for event in events)
            )

    def test_positive_paired_delta_scores_and_promotes_probationary_leaf(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            workspace = exp_dir / "workspace"
            write_harness(workspace)
            leaves = index_workspace(workspace)
            controller = DynamicBoundaryController(boundary_config(), exp_dir)
            controller.initialize_or_reconcile(leaves, iteration=1)
            target = "system_rule.frozen"
            controller.admit_agent_expansion_leaves(
                iteration=1,
                leaf_ids=[target],
                reason="evidence",
                leaves=leaves,
                evaluation_role="stream",
            )
            controller.register_candidate(
                "candidate-positive", [target], CandidateStatus.CHALLENGER
            )

            events = controller.sync_candidate_outcomes(
                {
                    "candidate-positive": candidate(
                        "candidate-positive",
                        target,
                        status=CandidateStatus.CHAMPION,
                        delta=0.1,
                    )
                }
            )

            self.assertIn(target, controller.state["active_leaf_ids"])
            self.assertNotIn(target, controller.state["probationary_leaf_ids"])
            self.assertEqual(controller.state["evidence"][target]["score"], 1)
            self.assertEqual(
                controller.state["evidence"][target]["validated_outcome_score"], 1
            )
            self.assertEqual(
                controller.state["evidence"][target]["inactivity_penalty"], 0
            )
            self.assertTrue(any("promoted" in event for event in events))

    def test_rolled_back_gain_keeps_performance_evidence_independent_of_retention(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            workspace = exp_dir / "workspace"
            write_harness(workspace)
            leaves = index_workspace(workspace)
            controller = DynamicBoundaryController(boundary_config(), exp_dir)
            controller.initialize_or_reconcile(leaves, iteration=1)
            target = "system_rule.frozen"
            controller.admit_agent_expansion_leaves(
                iteration=1,
                leaf_ids=[target],
                reason="evidence",
                leaves=leaves,
                evaluation_role="stream",
            )
            controller.register_candidate(
                "candidate-rollback", [target], CandidateStatus.CHALLENGER
            )

            events = controller.sync_candidate_outcomes(
                {
                    "candidate-rollback": candidate(
                        "candidate-rollback",
                        target,
                        status=CandidateStatus.ROLLED_BACK,
                        delta=0.1,
                    )
                }
            )

            evidence = controller.state["evidence"][target]
            self.assertEqual(evidence["score"], 1)
            self.assertEqual(evidence["validated_outcome_score"], 1)
            self.assertEqual(evidence["inactivity_penalty"], 0)
            self.assertIn(target, controller.editable_leaf_ids)
            self.assertEqual(evidence["cooldown_until_update"], 0)
            self.assertTrue(any("promoted" in event for event in events))

    def test_unvalidated_probation_expires_after_bounded_stream_iterations(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            workspace = exp_dir / "workspace"
            write_harness(workspace)
            leaves = index_workspace(workspace)
            controller = DynamicBoundaryController(
                boundary_config(
                    update_interval_stream_batches=10,
                    max_probation_updates=2,
                    inactivity_penalty_updates=100,
                ),
                exp_dir,
            )
            controller.initialize_or_reconcile(leaves, iteration=1)
            target = "system_rule.frozen"
            controller.admit_agent_expansion_leaves(
                iteration=1,
                leaf_ids=[target],
                reason="evidence",
                leaves=leaves,
                evaluation_role="stream",
            )

            first = controller.finalize_stream_batch(iteration=1, leaves=leaves)
            controller.prepare_stream_batch(iteration=2, leaves=leaves)
            second = controller.finalize_stream_batch(iteration=2, leaves=leaves)
            controller.prepare_stream_batch(iteration=3, leaves=leaves)
            third = controller.finalize_stream_batch(iteration=3, leaves=leaves)

            self.assertFalse(any("expired unvalidated" in event for event in first))
            self.assertFalse(any("expired unvalidated" in event for event in second))
            self.assertTrue(any(target in event for event in third))
            self.assertNotIn(target, controller.editable_leaf_ids)

    def test_negative_paired_delta_is_periodically_contracted(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            workspace = exp_dir / "workspace"
            write_harness(workspace)
            leaves = index_workspace(workspace)
            controller = DynamicBoundaryController(
                boundary_config(
                    update_interval_stream_batches=1,
                    inactivity_penalty_updates=100,
                    max_contract_per_update=1,
                ),
                exp_dir,
            )
            controller.initialize_or_reconcile(leaves, iteration=1)
            target = "tool.run.description"
            controller.prepare_stream_batch(iteration=1, leaves=leaves)
            controller.register_candidate(
                "candidate-negative", [target], CandidateStatus.CHALLENGER
            )
            controller.sync_candidate_outcomes(
                {
                    "candidate-negative": candidate(
                        "candidate-negative",
                        target,
                        status=CandidateStatus.ROLLED_BACK,
                        delta=-0.1,
                    )
                }
            )

            events = controller.finalize_stream_batch(
                iteration=1, leaves=leaves, selected_leaf_ids=[target]
            )

            self.assertEqual(controller.state["evidence"][target]["score"], -1)
            self.assertNotIn(target, controller.editable_leaf_ids)
            self.assertTrue(
                any(target in event and "contracted" in event for event in events)
            )

    def test_legacy_inactivity_decay_does_not_contract_without_negative_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            workspace = exp_dir / "workspace"
            write_harness(workspace)
            leaves = index_workspace(workspace)
            config = boundary_config(
                update_interval_stream_batches=1,
                inactivity_penalty_updates=1,
                max_contract_per_update=1,
                seed={
                    "include_long_term_memory": False,
                    "include_memory_policies": False,
                    "include_conservative_tool_guidance": False,
                    "leaf_ids": ["system_rule.frozen"],
                    "patterns": [],
                },
            )
            controller = DynamicBoundaryController(config, exp_dir)
            controller.initialize_or_reconcile(leaves, iteration=1)

            controller.finalize_stream_batch(iteration=1, leaves=leaves)

            self.assertEqual(
                controller.state["evidence"]["system_rule.frozen"]["score"], -1
            )
            evidence = controller.state["evidence"]["system_rule.frozen"]
            self.assertEqual(evidence["validated_outcome_score"], 0)
            self.assertEqual(evidence["inactivity_penalty"], 1)
            self.assertEqual(evidence["failed_uses"], 0)
            self.assertIn("system_rule.frozen", controller.editable_leaf_ids)

    def test_boundary_review_exposes_only_eligible_frozen_leaves(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            workspace = exp_dir / "workspace"
            write_harness(workspace)
            leaves = index_workspace(workspace)
            controller = DynamicBoundaryController(boundary_config(), exp_dir)
            controller.initialize_or_reconcile(leaves, iteration=1)
            cooldown_leaf = "system_rule.frozen"
            controller.state["evidence"][cooldown_leaf]["cooldown_until_update"] = 2

            context = controller.query_context(leaves)
            exposed_ids = {item["leaf_id"] for item in context["frozen"]}

            self.assertNotIn(cooldown_leaf, exposed_ids)
            self.assertEqual(context["ineligible_frozen_counts"]["cooldown"], 1)
            events = controller.admit_agent_expansion_leaves(
                iteration=1,
                leaf_ids=[cooldown_leaf],
                reason="stale request",
                leaves=leaves,
                evaluation_role="stream",
            )
            self.assertNotIn(cooldown_leaf, controller.editable_leaf_ids)
            self.assertTrue(any("cooldown" in event for event in events))

    def test_legacy_state_migrates_and_restores_causal_score_and_probation_age(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            workspace = exp_dir / "workspace"
            write_harness(workspace)
            leaves = index_workspace(workspace)
            controller = DynamicBoundaryController(boundary_config(), exp_dir)
            controller.initialize_or_reconcile(leaves, iteration=1)
            target = "system_rule.frozen"
            controller.state["active_leaf_ids"] = [target]
            controller.state["evidence"][target].update(
                {"score": -2, "failed_uses": 0, "crash_count": 0}
            )
            controller.state["evidence"][target].pop("validated_outcome_score")
            controller.state["evidence"][target].pop("inactivity_penalty")
            controller.state["evidence"][target].pop("probationary_since_iteration")
            controller.state["schema_version"] = "0.4"
            controller._save()

            migrated = DynamicBoundaryController(boundary_config(), exp_dir)
            evidence = migrated.state["evidence"][target]
            self.assertEqual(migrated.state["schema_version"], "0.7")
            self.assertEqual(evidence["validated_outcome_score"], 0)
            self.assertEqual(evidence["inactivity_penalty"], 2)
            self.assertEqual(evidence["score"], -2)

            snapshot = exp_dir / "runs/iteration_002/input"
            snapshot.mkdir(parents=True)
            migrated.snapshot(snapshot, leaves, iteration=2)
            migrated.state["active_leaf_ids"] = []
            migrated._save()
            self.assertTrue(restore_dynamic_boundary_state(exp_dir, 2))
            restored = DynamicBoundaryController(boundary_config(), exp_dir)
            self.assertIn(target, restored.state["active_leaf_ids"])
            self.assertEqual(restored.state["evidence"][target], evidence)

    def test_crash_immediately_contracts_touched_leaf(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            workspace = exp_dir / "workspace"
            write_harness(workspace)
            leaves = index_workspace(workspace)
            controller = DynamicBoundaryController(boundary_config(), exp_dir)
            controller.initialize_or_reconcile(leaves, iteration=1)
            target = "tool.run.description"
            controller.prepare_stream_batch(iteration=1, leaves=leaves)
            controller.register_candidate(
                "candidate-crash", [target], CandidateStatus.CHALLENGER
            )

            events = controller.sync_candidate_outcomes(
                {
                    "candidate-crash": candidate(
                        "candidate-crash",
                        target,
                        status=CandidateStatus.ROLLED_BACK,
                        delta=-0.5,
                        exception_count=2,
                    )
                }
            )

            evidence = controller.state["evidence"][target]
            self.assertNotIn(target, controller.editable_leaf_ids)
            self.assertEqual(evidence["score"], -2)
            self.assertEqual(evidence["validated_outcome_score"], -2)
            self.assertEqual(evidence["inactivity_penalty"], 0)
            self.assertEqual(evidence["crash_count"], 1)
            self.assertGreater(evidence["cooldown_until_update"], 0)
            self.assertNotIn(
                target, controller.state["permanently_locked_leaf_ids"]
            )
            self.assertTrue(
                any("emergency-contracted" in event for event in events)
            )
            score_event = next(
                item
                for item in reversed(controller.state["history"])
                if item.get("event") == "candidate_leaf_scores_updated"
            )
            self.assertEqual(score_event["reward"], -2)

    def test_formal_harness_load_failure_uses_cooldown_and_allows_a_repaired_proposal(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            workspace = exp_dir / "workspace"
            write_harness(workspace)
            leaves = index_workspace(workspace)
            targets = ["system_rule.frozen", "tool.run.description"]
            controller = DynamicBoundaryController(
                boundary_config(
                    seed={
                        "leaf_ids": targets,
                        "include_long_term_memory": False,
                        "include_memory_policies": False,
                        "include_conservative_tool_guidance": False,
                    }
                ),
                exp_dir,
            )
            controller.initialize_or_reconcile(leaves, iteration=1)
            controller.register_candidate(
                "candidate-broken-middleware",
                targets,
                CandidateStatus.CHALLENGER,
            )
            broken = CandidateRecord(
                candidate_id="candidate-broken-middleware",
                source_iteration=1,
                baseline_iteration=1,
                baseline_pass_rate=0.5,
                baseline_task_results={"task-a": "pass", "task-b": "fail"},
                baseline_exception_count=0,
                change_ids=["change-1"],
                leaf_ids=targets,
                failure_patterns=["broken middleware import"],
                status=CandidateStatus.ROLLED_BACK,
                observations=[
                    CandidateObservation(
                        iteration=1,
                        pass_rate=0.0,
                        global_delta=-0.5,
                        fixed_tasks=[],
                        regressed_tasks=["task-a"],
                        passed_gate=False,
                        reason="all tasks failed while loading middleware",
                        exception_count=2,
                        exception_delta=2,
                        harness_load_failure=True,
                        harness_load_failure_reason=(
                            "ModuleNotFoundError: no module named"
                        ),
                    )
                ],
            )

            events = controller.sync_candidate_outcomes(
                {broken.candidate_id: broken}
            )

            self.assertEqual(controller.state["permanently_locked_leaf_ids"], [])
            self.assertTrue(set(targets).isdisjoint(controller.editable_leaf_ids))
            self.assertTrue(any("emergency-contracted" in event for event in events))
            self.assertEqual(controller.query_context(leaves)["permanently_locked_count"], 0)
            expansion_events = controller.admit_agent_expansion_leaves(
                iteration=2, leaf_ids=targets, reason="repair after crash",
                leaves=leaves, evaluation_role="stream",
            )
            self.assertTrue(any("cooldown" in event for event in expansion_events))
            restored = DynamicBoundaryController(boundary_config(), exp_dir)
            restored.initialize_or_reconcile(leaves, iteration=2)
            self.assertTrue(set(targets).isdisjoint(restored.editable_leaf_ids))
            restored.prepare_stream_batch(iteration=1, leaves=leaves)
            restored.finalize_stream_batch(iteration=1, leaves=leaves)
            restored.prepare_stream_batch(iteration=2, leaves=leaves)
            restored.finalize_stream_batch(iteration=2, leaves=leaves)
            restored.admit_agent_expansion_leaves(
                iteration=2, leaf_ids=targets, reason="new implementation after cooldown",
                leaves=leaves, evaluation_role="stream",
            )
            self.assertTrue(set(targets).issubset(restored.editable_leaf_ids))

    def test_unpaired_observation_does_not_update_leaf_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            input_dir = exp_dir / "runs/iteration_001/input"
            workspace = input_dir / "workspace"
            write_harness(workspace)
            runtime = AtomicEvolutionRuntime(boundary_config(), exp_dir)
            leaves = runtime.index_snapshot(input_dir, workspace, iteration=1)
            target = "tool.run.description"
            record = CandidateRecord(
                candidate_id="candidate-unpaired",
                source_iteration=1,
                baseline_iteration=1,
                baseline_pass_rate=0.5,
                baseline_task_results={"task-a": "fail", "task-b": "pass"},
                baseline_exception_count=0,
                change_ids=["change-1"],
                leaf_ids=[target],
                failure_patterns=["pattern"],
                status=CandidateStatus.CHALLENGER,
            )
            runtime.controller.state.candidates[record.candidate_id] = record
            runtime.controller.state.active_candidate_id = record.candidate_id
            runtime.dynamic_boundary.register_candidate(
                record.candidate_id, [target], CandidateStatus.CHALLENGER
            )

            runtime.observe(
                2,
                {
                    "pass_rate": 1.0,
                    "n_exception": 0,
                    "task_results": {"other-a": "pass", "other-b": "pass"},
                },
                None,
                paired_boundary_evidence=False,
            )

            self.assertEqual(runtime.dynamic_boundary.state["evidence"][target]["score"], 0)
            self.assertNotIn(
                record.candidate_id,
                runtime.dynamic_boundary.state["processed_candidate_outcomes"],
            )
            self.assertIn(target, leaves)


if __name__ == "__main__":
    unittest.main()
