import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

import evolve
from agents.evolve_agent.tools.file_tools import glob_tool
from agents.evolve_agent.tools.session_tools.submit_boundary_expansion import (
    submit_boundary_expansion,
)
from evolution_strategies import parse_boundary_expansion


class EvolutionExplorationTests(unittest.TestCase):
    def test_free_selection_glob_rejects_paths_outside_masked_workspace(self):
        sandbox = SimpleNamespace(work_dir=Path("/workspace"))
        with (
            patch.dict(
                os.environ,
                {"EVOLVE_FREE_SELECTION_WORKSPACE_ONLY": "1"},
            ),
            patch.object(glob_tool, "get_sandbox", return_value=sandbox),
            patch.object(
                glob_tool,
                "resolve_path",
                side_effect=lambda path, _sandbox: path,
            ),
        ):
            result = glob_tool.glob(
                "**/code_agent.yaml",
                dir_path="/",
            )

        self.assertEqual(
            result["error"]["type"],
            "PATH_OUTSIDE_WORKSPACE",
        )

    def test_main_agent_edits_while_boundary_review_is_read_only(self):
        root = Path(__file__).resolve().parents[1]
        boundary = yaml.safe_load(
            root.joinpath("agents/evolve_agent/evolve_boundary_agent.yaml").read_text(
                encoding="utf-8"
            )
        )
        execution = yaml.safe_load(
            root.joinpath("agents/evolve_agent/evolve_agent.yaml").read_text(
                encoding="utf-8"
            )
        )
        boundary_tools = {tool["name"] for tool in boundary["tools"]}
        execution_tools = {tool["name"] for tool in execution["tools"]}

        self.assertEqual(boundary["stop_tools"], ["submit_boundary_expansion"])
        self.assertLessEqual(boundary["max_iterations"], 40)
        self.assertIn("submit_boundary_expansion", boundary_tools)
        self.assertIn("edit_atomic_leaf", execution_tools)
        self.assertTrue(
            boundary_tools.isdisjoint(
                {
                    "write_file",
                    "replace",
                    "edit_atomic_leaf",
                    "run_shell_command",
                    "read_file",
                    "search_file_content",
                    "glob",
                    "list_directory",
                }
            )
        )

    def test_prompt_assigns_subset_selection_to_main_agent(self):
        prompt = Path(__file__).resolve().parents[1].joinpath(
            "agents/evolve_agent/evolve_prompt.md"
        ).read_text(encoding="utf-8")

        self.assertIn("Choose the scope needed to fix the observed failure mechanisms", prompt)
        self.assertIn("create:<component>", prompt)
        self.assertIn('evolution_phase == "boundary"', prompt)

    def test_boundary_review_can_return_zero_or_multiple_leaves(self):
        empty = parse_boundary_expansion(submit_boundary_expansion([], "no expansion"))
        multiple = parse_boundary_expansion(
            submit_boundary_expansion(
                ["leaf.b", "leaf.a", "leaf.b"], "both are needed"
            )
        )

        self.assertEqual(empty.leaf_ids, ())
        self.assertEqual(multiple.leaf_ids, ("leaf.a", "leaf.b"))
        self.assertEqual(multiple.reason, "both are needed")

    def test_boundary_parser_unwraps_double_encoded_transport_json(self):
        raw = submit_boundary_expansion(
            ["create:skills"], "a reusable skill is evidence-backed"
        )

        decision = parse_boundary_expansion(json.dumps(raw))

        self.assertEqual(decision.leaf_ids, ("create:skills",))
        self.assertIsNone(decision.parse_error)

    def test_boundary_review_receives_authoritative_quarantine_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snapshot = root / "snapshot"
            workspace = root / "workspace"
            snapshot.mkdir()
            workspace.mkdir()
            for directory in (snapshot, workspace):
                directory.joinpath("systemprompt.md").write_text(
                    "Champion\n", encoding="utf-8"
                )
            registration = SimpleNamespace(
                candidate_id="candidate-invalid",
                status="rolled_back",
                restored=True,
                leaf_ids=["leaf.allowed", "leaf.frozen"],
                reason="leaf.frozen was outside B_t",
            )

            outcome = evolve.build_boundary_review_outcome(
                registration=registration,
                validation_outcome=None,
                snapshot_dir=snapshot,
                workspace_dir=workspace,
            )
            query = evolve.build_boundary_expansion_query(
                evolve_result="The attempted change was applied.",
                max_leaves=2,
                controller_outcome=outcome,
                boundary_context={
                    "active": [{"leaf_id": "leaf.allowed", "score": -1}],
                    "probationary": [],
                },
            )

        self.assertEqual(
            outcome["current_workspace_state"],
            "restored_champion_after_quarantine",
        )
        self.assertEqual(outcome["post_check_changed_paths"], [])
        self.assertIn('"restored": true', query)
        self.assertIn('"score": -1', query)
        self.assertNotIn("base query", query)
        self.assertIn("current accumulated boundary below is authoritative", query)
        self.assertIn("Do not describe attempted changes as applied", query)
        self.assertIn("embeds the complete active", query)
        self.assertIn("currently eligible frozen leaf inventory", query)
        self.assertIn("cooldown, unknown, and structural IDs are invalid", query)
        self.assertIn("Do not search the filesystem", query)

    def test_incomplete_evolve_markers_are_fail_closed_signals(self):
        self.assertEqual(
            evolve.incomplete_evolve_reason(
                "partial edits\n\n[Error: Prompt too long (60393 tokens) "
                "exceeds maximum context (60000 tokens). Execution stopped.]"
            ),
            "prompt_too_long",
        )
        self.assertEqual(
            evolve.incomplete_evolve_reason(
                "partial edits\n\n[Note: Maximum iteration limit reached]"
            ),
            "maximum_iterations",
        )
        self.assertIsNone(evolve.incomplete_evolve_reason("Completed normally."))

    def test_boundary_review_knows_incomplete_evolution_was_restored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snapshot = root / "snapshot"
            workspace = root / "workspace"
            snapshot.mkdir()
            workspace.mkdir()
            for directory in (snapshot, workspace):
                directory.joinpath("systemprompt.md").write_text(
                    "Champion\n", encoding="utf-8"
                )

            outcome = evolve.build_boundary_review_outcome(
                registration=None,
                validation_outcome=None,
                snapshot_dir=snapshot,
                workspace_dir=workspace,
                evolution_abort_reason="prompt_too_long",
            )

        self.assertEqual(
            outcome["current_workspace_state"],
            "restored_champion_after_incomplete_evolution",
        )
        self.assertFalse(outcome["evolution_attempt"]["completed"])
        self.assertEqual(
            outcome["evolution_attempt"]["abort_reason"], "prompt_too_long"
        )
        self.assertEqual(outcome["post_check_changed_paths"], [])

    def test_boundary_review_receives_paired_validation_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snapshot = root / "snapshot"
            workspace = root / "workspace"
            snapshot.mkdir()
            workspace.mkdir()
            for directory in (snapshot, workspace):
                directory.joinpath("systemprompt.md").write_text(
                    "Champion\n", encoding="utf-8"
                )
            registration = SimpleNamespace(
                candidate_id="candidate-regressed",
                status="challenger",
                restored=False,
                leaf_ids=["leaf.allowed"],
                reason=None,
            )

            outcome = evolve.build_boundary_review_outcome(
                registration=registration,
                validation_outcome={
                    "action": "rollback",
                    "reason": "paired pass rate regressed",
                    "baseline_stats": {"pass_rate": 0.4, "n_pass": 4, "n_total": 10},
                    "validation_stats": {"pass_rate": 0.2, "n_pass": 2, "n_total": 10},
                },
                snapshot_dir=snapshot,
                workspace_dir=workspace,
            )

        self.assertEqual(
            outcome["current_workspace_state"],
            "restored_champion_after_validation",
        )
        self.assertEqual(outcome["paired_validation"]["pass_rate_delta"], -0.2)
        self.assertEqual(outcome["paired_validation"]["action"], "rollback")


if __name__ == "__main__":
    unittest.main()
