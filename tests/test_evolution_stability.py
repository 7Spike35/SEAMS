import json
import tempfile
import unittest
from pathlib import Path

from evolution_strategies import (
    CandidateStatus,
    EvolutionController,
    StabilityPolicy,
)
from evolution_strategies.stability import CandidateRecord
from evolution_strategies.leaves import (
    ComponentKind,
    LeafChange,
    LeafChangeKind,
    LeafMutability,
)


def manifest(iteration=1, leaf_ids=None, changes=1):
    leaf_ids = leaf_ids or ["system_rules:systemprompt.md#root/list_item-001"]
    return {
        "iteration": iteration,
        "changes": [
            {
                "id": f"chg-{index}",
                "failure_pattern": f"pattern-{index}",
                "target_leaf_ids": leaf_ids,
            }
            for index in range(1, changes + 1)
        ],
    }


class EvolutionStabilityTests(unittest.TestCase):
    def test_discarded_boundary_probe_restores_h0_incumbent_but_keeps_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = EvolutionController(
                Path(tmp),
                StabilityPolicy(
                    enabled=True,
                    probation_windows=1,
                    min_global_improvement=0.0,
                    min_fixed_tasks=0,
                ),
            )
            controller.bootstrap_champion(1, {"pass_rate": 0.4})
            record = controller.register_candidate(
                manifest(iteration=2),
                baseline_iteration=2,
                baseline_pass_rate=0.4,
            )
            controller.observe_evaluation(
                2,
                {"pass_rate": 0.5, "n_exception": 0},
                None,
                allow_same_iteration=True,
            )
            self.assertEqual(record.status, CandidateStatus.CHAMPION)

            controller.reset_after_discarded_probe(
                iteration=2,
                baseline_iteration=1,
                baseline_stats={"pass_rate": 0.4},
            )

            self.assertIn(record.candidate_id, controller.state.candidates)
            self.assertEqual(record.status, CandidateStatus.RETIRED)
            self.assertIsNone(controller.state.active_candidate_id)
            self.assertIsNone(controller.state.champion_candidate_id)
            self.assertEqual(controller.state.champion_iteration, 1)
            self.assertEqual(controller.state.champion_pass_rate, 0.4)

    def test_net_ten_point_regression_budget_replaces_individual_vetoes(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = StabilityPolicy(
                enabled=True,
                probation_windows=1,
                max_regressed_tasks=None,
                max_exception_increase=None,
                max_global_regression=0.10,
                min_global_improvement=-0.10,
                min_fixed_tasks=0,
                auto_rollback=True,
            )
            baseline_results = {
                **{f"pass-{index}": "pass" for index in range(12)},
                **{f"fail-{index}": "fail" for index in range(8)},
            }
            controller = EvolutionController(Path(tmp), policy)
            controller.bootstrap_champion(1, {"pass_rate": 0.60})
            controller.register_candidate(
                manifest(),
                baseline_iteration=1,
                baseline_pass_rate=0.60,
                baseline_task_results=baseline_results,
                baseline_exception_count=0,
            )
            current_results = dict(baseline_results)
            for task in ("pass-0", "pass-1", "pass-2"):
                current_results[task] = "fail"
            current_results["fail-0"] = "pass"
            current_results["fail-1"] = "exception"

            decision = controller.observe_evaluation(
                2,
                {
                    "pass_rate": 0.50,
                    "n_exception": 1,
                    "task_results": current_results,
                },
                None,
            )

            self.assertEqual(decision.action, "promote")

    def test_more_than_ten_point_net_regression_still_rolls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = StabilityPolicy(
                enabled=True,
                probation_windows=1,
                max_regressed_tasks=None,
                max_exception_increase=None,
                max_global_regression=0.10,
                min_global_improvement=-0.10,
                min_fixed_tasks=0,
                auto_rollback=True,
            )
            controller = EvolutionController(Path(tmp), policy)
            controller.bootstrap_champion(1, {"pass_rate": 0.60})
            controller.register_candidate(
                manifest(), baseline_iteration=1, baseline_pass_rate=0.60
            )

            decision = controller.observe_evaluation(
                2,
                {"pass_rate": 0.45, "n_exception": 2},
                None,
            )

            self.assertEqual(decision.action, "rollback")
            self.assertIn("exceeds regression budget", decision.reason)

    def test_single_non_regression_window_promotes_unchanged_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = StabilityPolicy(
                enabled=True,
                probation_windows=1,
                max_regressed_tasks=1,
                max_exception_increase=0,
                max_global_regression=0.0,
                min_global_improvement=0.0,
                min_fixed_tasks=0,
                auto_rollback=True,
            )
            controller = EvolutionController(Path(tmp), policy)
            controller.bootstrap_champion(1, {"pass_rate": 0.5})
            candidate = controller.register_candidate(
                manifest(),
                baseline_iteration=1,
                baseline_pass_rate=0.5,
                baseline_task_results={"task-a": "pass", "task-b": "fail"},
            )

            decision = controller.observe_evaluation(
                2,
                {
                    "pass_rate": 0.5,
                    "n_exception": 0,
                    "task_results": {"task-a": "pass", "task-b": "fail"},
                },
                {"regressed": []},
            )

            self.assertEqual(decision.action, "promote")
            self.assertTrue(decision.target_confirmed)
            self.assertEqual(candidate.status, CandidateStatus.CHAMPION)

    def test_same_iteration_validation_uses_the_real_iteration_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = StabilityPolicy(
                enabled=True,
                probation_windows=1,
                min_global_improvement=0.10,
                min_fixed_tasks=1,
            )
            controller = EvolutionController(Path(tmp), policy)
            controller.bootstrap_champion(1, {"pass_rate": 0.0})
            candidate = controller.register_candidate(
                manifest(iteration=1),
                baseline_iteration=1,
                baseline_pass_rate=0.0,
                baseline_task_results={"task-a": "fail"},
            )

            decision = controller.observe_evaluation(
                1,
                {
                    "pass_rate": 1.0,
                    "n_exception": 0,
                    "task_results": {"task-a": "pass"},
                },
                None,
                allow_same_iteration=True,
            )

            self.assertEqual(decision.action, "promote")
            self.assertEqual(candidate.observations[0].iteration, 1)
            self.assertEqual(controller.state.champion_iteration, 1)
            self.assertEqual(
                controller.state.champion_candidate_id,
                candidate.candidate_id,
            )

    def test_new_champion_retires_the_previous_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = StabilityPolicy(
                enabled=True,
                probation_windows=1,
                min_global_improvement=0.10,
                min_fixed_tasks=1,
            )
            controller = EvolutionController(Path(tmp), policy)
            controller.bootstrap_champion(1, {"pass_rate": 0.0})
            first = controller.register_candidate(
                manifest(iteration=1),
                baseline_iteration=1,
                baseline_pass_rate=0.0,
                baseline_task_results={"task-a": "fail"},
            )
            controller.observe_evaluation(
                1,
                {"pass_rate": 1.0, "task_results": {"task-a": "pass"}},
                None,
                allow_same_iteration=True,
            )
            second = controller.register_candidate(
                manifest(iteration=2),
                baseline_iteration=2,
                baseline_pass_rate=0.0,
                baseline_task_results={"task-b": "fail"},
            )
            controller.observe_evaluation(
                2,
                {"pass_rate": 1.0, "task_results": {"task-b": "pass"}},
                None,
                allow_same_iteration=True,
            )

            self.assertEqual(first.status, CandidateStatus.RETIRED)
            self.assertEqual(second.status, CandidateStatus.CHAMPION)
            self.assertEqual(
                controller.state.champion_candidate_id,
                second.candidate_id,
            )

    def test_legacy_state_keeps_only_latest_promoted_candidate_as_champion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = CandidateRecord(
                candidate_id="candidate-1",
                source_iteration=1,
                baseline_iteration=1,
                baseline_pass_rate=0.0,
                baseline_task_results={},
                change_ids=["change-1"],
                leaf_ids=["leaf-1"],
                failure_patterns=[],
                status=CandidateStatus.CHAMPION,
            )
            second = CandidateRecord(
                candidate_id="candidate-2",
                source_iteration=2,
                baseline_iteration=2,
                baseline_pass_rate=0.0,
                baseline_task_results={},
                change_ids=["change-2"],
                leaf_ids=["leaf-2"],
                failure_patterns=[],
                status=CandidateStatus.CHAMPION,
            )
            root.joinpath("evolution_control.json").write_text(
                json.dumps(
                    {
                        "schema_version": "0.1",
                        "champion_iteration": 2,
                        "champion_pass_rate": 1.0,
                        "active_candidate_id": None,
                        "candidates": {
                            first.candidate_id: first.to_dict(),
                            second.candidate_id: second.to_dict(),
                        },
                        "transitions": [
                            {
                                "iteration": 1,
                                "candidate_id": first.candidate_id,
                                "from": "challenger",
                                "to": "champion",
                                "reason": "promoted",
                            },
                            {
                                "iteration": 2,
                                "candidate_id": second.candidate_id,
                                "from": "challenger",
                                "to": "champion",
                                "reason": "promoted",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            controller = EvolutionController(root, StabilityPolicy(enabled=True))

            self.assertEqual(
                controller.state.champion_candidate_id,
                second.candidate_id,
            )
            self.assertEqual(
                controller.state.candidates[first.candidate_id].status,
                CandidateStatus.RETIRED,
            )
            self.assertEqual(
                controller.state.candidates[second.candidate_id].status,
                CandidateStatus.CHAMPION,
            )

    def test_challenger_requires_two_probation_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = StabilityPolicy(enabled=True, probation_windows=2)
            controller = EvolutionController(Path(tmp), policy)
            controller.bootstrap_champion(1, {"pass_rate": 0.5})
            candidate = controller.register_candidate(
                manifest(),
                baseline_iteration=1,
                baseline_pass_rate=0.5,
                baseline_task_results={"old-pass": "pass", "old-fail": "fail"},
            )
            self.assertEqual(candidate.status, CandidateStatus.CHALLENGER)

            first = controller.observe_evaluation(
                2,
                {
                    "pass_rate": 0.6,
                    "task_results": {"old-pass": "pass", "old-fail": "pass"},
                },
                {"regressed": []},
            )
            self.assertEqual(first.action, "probation")
            self.assertTrue(first.freeze_evolution)
            self.assertFalse(first.target_confirmed)

            second = controller.observe_evaluation(
                3,
                {
                    "pass_rate": 0.58,
                    "task_results": {"old-pass": "pass", "old-fail": "pass"},
                },
                {"regressed": []},
            )
            self.assertEqual(second.action, "promote")
            self.assertTrue(second.freeze_evolution)
            self.assertTrue(second.target_confirmed)
            self.assertEqual(candidate.status, CandidateStatus.CHAMPION)
            self.assertEqual(controller.state.champion_iteration, 3)

    def test_harmful_candidate_requests_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = StabilityPolicy(
                enabled=True, probation_windows=2, auto_rollback=True
            )
            controller = EvolutionController(Path(tmp), policy)
            controller.bootstrap_champion(1, {"pass_rate": 0.7})
            controller.register_candidate(
                manifest(), baseline_iteration=1, baseline_pass_rate=0.7
            )
            decision = controller.observe_evaluation(
                2,
                {"pass_rate": 0.6},
                {"regressed": ["protected-task"]},
            )
            self.assertEqual(decision.action, "rollback")
            self.assertEqual(decision.rollback_iteration, 1)
            self.assertTrue(decision.freeze_evolution)

    def test_candidate_with_new_exception_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = StabilityPolicy(
                enabled=True,
                probation_windows=2,
                min_global_improvement=0.05,
                min_fixed_tasks=1,
                max_exception_increase=0,
                auto_rollback=True,
            )
            controller = EvolutionController(Path(tmp), policy)
            controller.bootstrap_champion(1, {"pass_rate": 0.5})
            controller.register_candidate(
                manifest(),
                baseline_iteration=1,
                baseline_pass_rate=0.5,
                baseline_task_results={"old-pass": "pass", "old-fail": "fail"},
                baseline_exception_count=0,
            )
            decision = controller.observe_evaluation(
                2,
                {
                    "pass_rate": 0.5,
                    "n_exception": 1,
                    "task_results": {"old-pass": "exception", "old-fail": "pass"},
                },
                {"regressed": ["old-pass"]},
            )
            self.assertEqual(decision.action, "rollback")
            self.assertIn("exception count increased", decision.reason)

    def test_candidate_observation_preserves_harness_load_failure_attribution(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = EvolutionController(
                Path(tmp),
                StabilityPolicy(
                    enabled=True,
                    probation_windows=1,
                    max_exception_increase=0,
                    auto_rollback=True,
                ),
            )
            controller.bootstrap_champion(1, {"pass_rate": 0.5})
            candidate = controller.register_candidate(
                manifest(),
                baseline_iteration=1,
                baseline_pass_rate=0.5,
                baseline_task_results={"task-a": "pass", "task-b": "fail"},
                baseline_exception_count=0,
            )

            controller.observe_evaluation(
                2,
                {
                    "pass_rate": 0.0,
                    "n_exception": 2,
                    "task_results": {
                        "task-a": "exception",
                        "task-b": "exception",
                    },
                    "harness_load_failure": True,
                    "harness_load_failure_reason": (
                        "ModuleNotFoundError: no module named"
                    ),
                },
                None,
            )

            observation = candidate.observations[-1]
            self.assertTrue(observation.harness_load_failure)
            self.assertEqual(
                observation.harness_load_failure_reason,
                "ModuleNotFoundError: no module named",
            )

    def test_exception_gate_only_rolls_back_above_severe_budget(self):
        def decision_for(exception_count: int):
            root = tempfile.TemporaryDirectory()
            self.addCleanup(root.cleanup)
            policy = StabilityPolicy(
                enabled=True,
                probation_windows=1,
                max_regressed_tasks=None,
                max_exception_increase=4,
                max_global_regression=0.0,
                min_global_improvement=0.0,
                min_fixed_tasks=0,
                auto_rollback=True,
            )
            controller = EvolutionController(Path(root.name), policy)
            controller.bootstrap_champion(1, {"pass_rate": 0.5})
            controller.register_candidate(
                manifest(),
                baseline_iteration=1,
                baseline_pass_rate=0.5,
                baseline_exception_count=0,
            )
            return controller.observe_evaluation(
                2,
                {"pass_rate": 0.5, "n_exception": exception_count},
                None,
            )

        self.assertEqual(decision_for(4).action, "promote")
        severe = decision_for(5)
        self.assertEqual(severe.action, "rollback")
        self.assertIn("exceeding budget 4", severe.reason)

    def test_formal_gate_requires_two_fixes_and_ten_point_gain(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = StabilityPolicy(
                enabled=True,
                probation_windows=2,
                max_regressed_tasks=1,
                min_global_improvement=0.10,
                min_fixed_tasks=2,
                auto_rollback=True,
            )
            baseline_results = {
                **{f"pass-{index}": "pass" for index in range(12)},
                **{f"fail-{index}": "fail" for index in range(8)},
            }
            controller = EvolutionController(Path(tmp), policy)
            controller.bootstrap_champion(1, {"pass_rate": 0.6})
            controller.register_candidate(
                manifest(),
                baseline_iteration=1,
                baseline_pass_rate=0.6,
                baseline_task_results=baseline_results,
            )
            one_fix = dict(baseline_results)
            one_fix["fail-0"] = "pass"
            decision = controller.observe_evaluation(
                2,
                {"pass_rate": 0.65, "n_exception": 0, "task_results": one_fix},
                None,
            )
            self.assertEqual(decision.action, "rollback")
            self.assertIn("below minimum", decision.reason)
            self.assertIn("below minimum 2", decision.reason)

    def test_high_baseline_uses_reachable_promotion_thresholds(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = StabilityPolicy(
                enabled=True,
                probation_windows=2,
                max_regressed_tasks=0,
                min_global_improvement=0.10,
                min_fixed_tasks=2,
                auto_rollback=True,
            )
            baseline_results = {
                **{f"pass-{index}": "pass" for index in range(19)},
                "only-failure": "fail",
            }
            controller = EvolutionController(Path(tmp), policy)
            controller.bootstrap_champion(1, {"pass_rate": 0.95})
            controller.register_candidate(
                manifest(),
                baseline_iteration=1,
                baseline_pass_rate=0.95,
                baseline_task_results=baseline_results,
            )
            repaired = dict(baseline_results)
            repaired["only-failure"] = "pass"

            decision = controller.observe_evaluation(
                2,
                {"pass_rate": 1.0, "n_exception": 0, "task_results": repaired},
                None,
            )

            self.assertEqual(decision.action, "probation")
            self.assertIn("adaptive promotion thresholds", decision.reason)
            self.assertIn("fixed>=1", decision.reason)

    def test_perfect_baseline_requires_external_promotion_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = StabilityPolicy(
                enabled=True,
                probation_windows=2,
                min_global_improvement=0.10,
                min_fixed_tasks=2,
                auto_rollback=True,
            )
            baseline_results = {f"pass-{index}": "pass" for index in range(20)}
            controller = EvolutionController(Path(tmp), policy)
            controller.bootstrap_champion(1, {"pass_rate": 1.0})
            controller.register_candidate(
                manifest(),
                baseline_iteration=1,
                baseline_pass_rate=1.0,
                baseline_task_results=baseline_results,
            )

            decision = controller.observe_evaluation(
                2,
                {
                    "pass_rate": 1.0,
                    "n_exception": 0,
                    "task_results": baseline_results,
                },
                None,
            )

            self.assertEqual(decision.action, "rollback")
            self.assertIn("no failed tasks", decision.reason)

    def test_exact_decimal_threshold_is_not_rejected_by_float_roundoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = StabilityPolicy(
                enabled=True,
                probation_windows=2,
                min_global_improvement=0.10,
                min_fixed_tasks=1,
                max_regressed_tasks=1,
            )
            controller = EvolutionController(Path(tmp), policy)
            controller.bootstrap_champion(1, {"pass_rate": 0.5})
            controller.register_candidate(
                manifest(),
                baseline_iteration=1,
                baseline_pass_rate=0.5,
                baseline_task_results={"fixed": "fail"},
            )

            decision = controller.observe_evaluation(
                2,
                {"pass_rate": 0.6, "task_results": {"fixed": "pass"}},
                None,
            )

            self.assertEqual(decision.action, "probation")
            self.assertNotIn("below minimum", decision.reason)

    def test_exception_recovery_does_not_count_as_a_candidate_fix(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = StabilityPolicy(
                enabled=True,
                probation_windows=2,
                min_global_improvement=0.05,
                min_fixed_tasks=1,
                auto_rollback=True,
            )
            controller = EvolutionController(Path(tmp), policy)
            controller.bootstrap_champion(1, {"pass_rate": 0.33})
            controller.register_candidate(
                manifest(),
                baseline_iteration=1,
                baseline_pass_rate=0.33,
                baseline_task_results={
                    "stable-pass": "pass",
                    "stable-fail": "fail",
                    "infra-error": "exception",
                },
                baseline_exception_count=1,
            )
            decision = controller.observe_evaluation(
                2,
                {
                    "pass_rate": 0.66,
                    "n_exception": 0,
                    "task_results": {
                        "stable-pass": "pass",
                        "stable-fail": "fail",
                        "infra-error": "pass",
                    },
                },
                None,
            )

            self.assertEqual(decision.action, "rollback")
            self.assertIn("0 fixed tasks", decision.reason)

    def test_trust_region_rejects_over_broad_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = StabilityPolicy(enabled=True, max_leaf_changes=1)
            controller = EvolutionController(Path(tmp), policy)
            controller.bootstrap_champion(1, {"pass_rate": 0.5})
            candidate = controller.register_candidate(
                manifest(leaf_ids=["leaf-a", "leaf-b"]),
                baseline_iteration=1,
                baseline_pass_rate=0.5,
            )
            self.assertEqual(candidate.status, CandidateStatus.REJECTED)
            self.assertIn("Trust region exceeded", candidate.rejection_reason)

    def test_shared_change_set_counts_as_one_hypothesis(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = StabilityPolicy(
                enabled=True, max_leaf_changes=2, max_independent_hypotheses=1
            )
            controller = EvolutionController(Path(tmp), policy)
            controller.bootstrap_champion(1, {"pass_rate": 0.5})
            transaction = manifest(
                leaf_ids=["tool-description-leaf", "tool-implementation-leaf"],
                changes=2,
            )
            for change in transaction["changes"]:
                change["change_set_id"] = "tool-contract-transaction"
            candidate = controller.register_candidate(
                transaction, baseline_iteration=1, baseline_pass_rate=0.5
            )
            self.assertEqual(candidate.status, CandidateStatus.CHALLENGER)

    def test_undeclared_changed_leaf_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = StabilityPolicy(
                enabled=True,
                max_leaf_changes=3,
                require_leaf_targets=True,
            )
            controller = EvolutionController(Path(tmp), policy)
            controller.bootstrap_champion(1, {"pass_rate": 0.5})
            candidate = controller.register_candidate(
                manifest(leaf_ids=["declared-leaf"]),
                baseline_iteration=1,
                baseline_pass_rate=0.5,
                leaf_changes=[
                    LeafChange(
                        leaf_id="undeclared-leaf",
                        kind=LeafChangeKind.MODIFIED,
                        component=ComponentKind.SYSTEM_RULES,
                        path="systemprompt.md",
                        before_hash="a",
                        after_hash="b",
                    )
                ],
            )
            self.assertEqual(candidate.status, CandidateStatus.REJECTED)
            self.assertIn("Atomic boundary violation", candidate.rejection_reason)

    def test_explicit_runtime_episode_state_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = StabilityPolicy(enabled=True, require_leaf_targets=True)
            controller = EvolutionController(Path(tmp), policy)
            controller.bootstrap_champion(1, {"pass_rate": 0.5})
            leaf_id = "runtime:episode_memory#entries"
            candidate = controller.register_candidate(
                manifest(leaf_ids=[leaf_id]),
                baseline_iteration=1,
                baseline_pass_rate=0.5,
                leaf_changes=[
                    LeafChange(
                        leaf_id=leaf_id,
                        kind=LeafChangeKind.MODIFIED,
                        component=ComponentKind.SHORT_TERM_MEMORY,
                        path="<runtime>/episode_memory",
                        before_hash="a",
                        after_hash="b",
                        mutability=LeafMutability.EPISODIC_STATE,
                    )
                ],
            )
            self.assertEqual(candidate.status, CandidateStatus.REJECTED)
            self.assertIn("Frozen episodic state", candidate.rejection_reason)

    def test_short_term_memory_policy_is_not_frozen_by_component_kind(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = StabilityPolicy(enabled=True, require_leaf_targets=True)
            controller = EvolutionController(Path(tmp), policy)
            controller.bootstrap_champion(1, {"pass_rate": 0.5})
            leaf_id = "short_term_memory.recall_policy"
            candidate = controller.register_candidate(
                manifest(leaf_ids=[leaf_id]),
                baseline_iteration=1,
                baseline_pass_rate=0.5,
                leaf_changes=[
                    LeafChange(
                        leaf_id=leaf_id,
                        kind=LeafChangeKind.MODIFIED,
                        component=ComponentKind.SHORT_TERM_MEMORY,
                        path="ShortTermMEMORY.md",
                        before_hash="a",
                        after_hash="b",
                        mutability=LeafMutability.EVOLVABLE,
                    )
                ],
            )
            self.assertEqual(candidate.status, CandidateStatus.CHALLENGER)

if __name__ == "__main__":
    unittest.main()
