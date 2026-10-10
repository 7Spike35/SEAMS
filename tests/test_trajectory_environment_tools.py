import json
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from evolution_strategies.batch_trajectory import write_batch_trajectory_environment


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "agents"
    / "evolve_agent"
    / "tools"
    / "trajectory_tools.py"
)
SPEC = importlib.util.spec_from_file_location("trajectory_tools_under_test", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
compare_trajectory_records = MODULE.compare_trajectory_records
get_batch_overview = MODULE.get_batch_overview
inspect_atomic_leaf = MODULE.inspect_atomic_leaf
inspect_tool_usage_contract = MODULE.inspect_tool_usage_contract
inspect_trajectory = MODULE.inspect_trajectory
list_trajectory_records = MODULE.list_trajectory_records
search_trajectory_content = MODULE.search_trajectory_content


def _write_trial(root: Path, name: str, *, passed: bool) -> None:
    trial = root / name
    (trial / "agent").mkdir(parents=True)
    (trial / "verifier").mkdir()
    messages = [
        {"role": "user", "content": "Put the apple in the fridge."},
        {
            "role": "assistant",
            "content": "I will inspect the fridge.",
            "tool_calls": [
                {
                    "name": "alfworld_action",
                    "input": {"action": "open fridge"},
                    "output": {
                        "observation": "fridge is open"
                        if passed
                        else "Nothing happens; repeated action",
                        "admissible_actions": [
                            "go to countertop 1",
                            "open fridge 1",
                        ],
                    },
                }
            ],
        },
    ]
    (trial / "agent" / "nexau_in_memory_tracer.cleaned.json").write_text(
        json.dumps({"user_message": messages[0]["content"], "messages": messages}),
        encoding="utf-8",
    )
    (trial / "episode.json").write_text("{}", encoding="utf-8")
    (trial / "result.json").write_text(
        json.dumps({"reward": int(passed)}), encoding="utf-8"
    )
    (trial / "verifier" / "reward.txt").write_text(
        "1" if passed else "0", encoding="utf-8"
    )
    (trial / "verifier" / "test-stdout.txt").write_text(
        "success" if passed else "goal not satisfied", encoding="utf-8"
    )


class TrajectoryEnvironmentToolTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.iteration_dir = self.root / "runs" / "iteration_002"
        self.input_dir = self.iteration_dir / "input"
        job = self.input_dir / "benchmark" / "job"
        _write_trial(job, "task-a__r0000001", passed=True)
        _write_trial(job, "task-a__r0000002", passed=False)
        self.environment = write_batch_trajectory_environment(
            iteration_dir=self.iteration_dir,
            job_dir=job,
            iteration=2,
            task_results={"task-a": "fail"},
            evaluation_role="stream",
        )
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.workspace.joinpath("systemprompt.md").write_text(
            "<!-- che-leaf: leaf.a -->\nVerify state.\n<!-- /che-leaf -->\n",
            encoding="utf-8",
        )
        self.input_dir.joinpath("atomic_leaves.json").write_text(
            json.dumps(
                {
                    "leaves": [
                        {
                            "leaf_id": "leaf.a",
                            "component": "system_rules",
                            "leaf_type": "explicit_section",
                            "locator": {
                                "path": "systemprompt.md",
                                "kind": "explicit_marker",
                                "selector": "leaf.a",
                                "start_line": 1,
                                "end_line": 3,
                            },
                            "mutability": "evolvable",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        self.input_dir.joinpath("modification_boundary.json").write_text(
            json.dumps({"active_leaf_ids": ["leaf.a"], "probationary_leaf_ids": []}),
            encoding="utf-8",
        )
        self.environment_patch = patch.dict(
            os.environ,
            {
                "EVOLVE_BATCH_ENVIRONMENT": str(self.environment),
                "EVOLVE_ITERATION_INPUT": str(self.input_dir),
                "EVOLVE_WORKSPACE_DIR": str(self.workspace),
            },
            clear=False,
        )
        self.environment_patch.start()

    def tearDown(self):
        self.environment_patch.stop()
        self.temporary.cleanup()

    def test_overview_list_inspect_search_and_compare(self):
        overview = get_batch_overview()
        self.assertEqual(overview["status"], "success")
        self.assertEqual(overview["rollout_count"], 2)
        self.assertEqual(overview["tool_usage_counts"]["alfworld_action"], 2)

        listed = list_trajectory_records(rollout_result="pass", limit=1)
        self.assertEqual(listed["total_matches"], 1)
        first_id = listed["records"][0]["record_id"]
        failed = list_trajectory_records(rollout_result="fail")
        self.assertEqual(failed["total_matches"], 1)
        second_id = failed["records"][0]["record_id"]

        inspected = inspect_trajectory(first_id, event_limit=1)
        self.assertEqual(inspected["status"], "success")
        self.assertEqual(len(inspected["events"]), 1)
        self.assertIsNotNone(inspected["next_event_offset"])

        searched = search_trajectory_content("repeated action")
        self.assertEqual(len(searched["matches"]), 1)
        self.assertEqual(searched["matches"][0]["record_id"], second_id)

        batch_search = search_trajectory_content("fridge", limit=200)
        self.assertEqual(batch_search["status"], "success")
        self.assertFalse(batch_search["truncated"])

        compared = compare_trajectory_records(first_id, second_id)
        self.assertTrue(compared["same_task"])
        self.assertEqual(compared["left"]["task_name"], "task-a")

    def test_inspect_atomic_leaf_reports_boundary_and_source(self):
        result = inspect_atomic_leaf("leaf.a", context_lines=30)

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["boundary_status"], "active_editable")
        self.assertEqual(result["boundary_status"], "active_editable")
        self.assertIn("Verify state.", result["source"])

    def test_large_observation_windows_are_accepted_and_clamped(self):
        record_id = list_trajectory_records(limit=1)["records"][0]["record_id"]
        inspected = inspect_trajectory(record_id, event_limit=200)

        self.assertEqual(inspected["status"], "success")
        self.assertEqual(inspected["event_limit"], 100)

        descriptions = MODULE_PATH.parents[1] / "tool_descriptions"
        leaf_schema = yaml.safe_load(
            descriptions.joinpath("inspect_atomic_leaf.tool.yaml").read_text(
                encoding="utf-8"
            )
        )
        trajectory_schema = yaml.safe_load(
            descriptions.joinpath("inspect_trajectory.tool.yaml").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(
            leaf_schema["input_schema"]["properties"]["context_lines"]["maximum"],
            50,
        )
        self.assertEqual(
            trajectory_schema["input_schema"]["properties"]["event_limit"]["maximum"],
            100,
        )

    def test_inspect_tool_usage_contract_returns_exact_runtime_evidence(self):
        result = inspect_tool_usage_contract("Tool: alfworld_action", limit=1)

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["observed_call_count"], 2)
        self.assertTrue(result["observed_calls_truncated"])
        self.assertEqual(len(result["observed_calls"]), 1)
        self.assertEqual(
            result["observed_calls"][0]["input"], {"action": "open fridge"}
        )
        self.assertEqual(
            result["returned_admissible_action_examples"],
            ["go to countertop 1", "open fridge 1"],
        )


if __name__ == "__main__":
    unittest.main()
