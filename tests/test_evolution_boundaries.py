import tempfile
import unittest
import json
from pathlib import Path

from evolution_strategies.boundary import (
    BoundaryViolation,
    assert_only_allowed_changes,
    snapshot_workspace,
)


class EvolutionBoundaryTests(unittest.TestCase):
    def test_context_only_allows_only_playbook(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "playbook.md").write_text("initial", encoding="utf-8")
            (root / "systemprompt.md").write_text("fixed", encoding="utf-8")
            before = snapshot_workspace(root)
            (root / "playbook.md").write_text("changed", encoding="utf-8")
            changes = assert_only_allowed_changes(
                before, snapshot_workspace(root), {"playbook.md"}
            )
            self.assertEqual(changes, {"playbook.md"})

            (root / "systemprompt.md").write_text("forbidden", encoding="utf-8")
            with self.assertRaises(BoundaryViolation):
                assert_only_allowed_changes(
                    before, snapshot_workspace(root), {"playbook.md"}
                )








    def test_restricted_evolution_returns_none_for_full_boundary(self):
        from experiment_modes import run_restricted_evolution

        config = {"evolution_strategy": {"type": "full"}}
        self.assertIsNone(
            run_restricted_evolution(
                config,
                workspace_dir=Path("/x"),
                job_dir=Path("/y"),
                iteration_dir=Path("/z"),
                before_snapshot={},
                evolve_llm={"model": "m"},
            )
        )


if __name__ == "__main__":
    unittest.main()
