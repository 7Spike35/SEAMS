import unittest

from experiment_modes import (
    augment_evaluation_stats,
    evaluation_backend,
    evolution_boundary,
    rollout_k,
    validate_mode_config,
)


class ExperimentModeTests(unittest.TestCase):
    def test_legacy_defaults_remain_harbor_full(self):
        config = {"harbor": {"k": 2}}
        self.assertEqual(evaluation_backend(config), "harbor")
        self.assertEqual(evolution_boundary(config), "full")
        self.assertEqual(rollout_k(config), 2)


    def test_atomic_control_is_rejected_for_restricted_boundaries(self):
        config = {
            "evolution_strategy": {"type": "context_only"},
            "evolution_control": {"enabled": True},
        }
        with self.assertRaisesRegex(ValueError, "Unknown evolution strategy"):
            validate_mode_config(config)

    def test_same_model_requirement_is_enforced(self):
        config = {
            "llm": {"model": "actor"},
            "evolve_agent": {"llm_config": {"model": "curator"}},
            "experiment": {"require_same_model": True},
        }
        with self.assertRaisesRegex(ValueError, "same model"):
            validate_mode_config(config)



if __name__ == "__main__":
    unittest.main()
