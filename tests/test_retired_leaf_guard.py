import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVOLVE_AGENT_ROOT = PROJECT_ROOT / "agents/evolve_agent"
if str(EVOLVE_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EVOLVE_AGENT_ROOT))

from tools.retired_leaf_guard import (  # noqa: E402
    BLOCKED_LEAVES_ENV,
    GUARD_LOG_ENV,
    SCHEMA_ROOT_ENV,
    enforce_retired_leaf_boundary,
)


class RetiredLeafGuardTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.input_root = self.root / "input"
        self.h0 = self.input_root / "workspace"
        self.workspace = self.root / "workspace"
        self.h0.mkdir(parents=True)
        (self.h0 / "systemprompt.md").write_text(
            "baseline system prompt\n",
            encoding="utf-8",
        )
        (self.h0 / "code_agent.yaml").write_text(
            "system_prompt: systemprompt.md\n",
            encoding="utf-8",
        )
        shutil.copytree(self.h0, self.workspace)
        self.guard_log = self.root / "guard.jsonl"
        self.environment = {
            "EVOLVE_WORKSPACE_DIR": str(self.workspace),
            BLOCKED_LEAVES_ENV: json.dumps(
                [
                    "create:system_rules",
                    "system_rules:systemprompt.md#root",
                ]
            ),
            SCHEMA_ROOT_ENV: str(self.h0),
            GUARD_LOG_ENV: str(self.guard_log),
        }

    def tearDown(self):
        self.temporary.cleanup()

    def test_blocked_edit_is_rolled_back_inside_same_tool_call(self):
        @enforce_retired_leaf_boundary
        def edit_system_prompt():
            (self.workspace / "systemprompt.md").write_text(
                "illegal change\n",
                encoding="utf-8",
            )
            return {"content": "written"}

        with patch.dict(os.environ, self.environment, clear=False):
            result = edit_system_prompt()

        self.assertEqual(
            (self.workspace / "systemprompt.md").read_text(encoding="utf-8"),
            "baseline system prompt\n",
        )
        self.assertEqual(
            result["error"]["type"],
            "FREE_SELECTION_RETIRED_REGION",
        )
        self.assertNotIn("leaf", result["content"].lower())
        event = json.loads(self.guard_log.read_text(encoding="utf-8"))
        self.assertEqual(event["action"], "tool_call_rolled_back")
        self.assertEqual(
            event["blocked_leaf_ids"],
            ["system_rules:systemprompt.md#root"],
        )

    def test_allowed_edit_survives_while_guard_is_active(self):
        @enforce_retired_leaf_boundary
        def create_skill():
            path = self.workspace / "skills" / "diagnose.md"
            path.parent.mkdir(parents=True)
            path.write_text("allowed\n", encoding="utf-8")
            return {"content": "written"}

        with patch.dict(os.environ, self.environment, clear=False):
            result = create_skill()

        self.assertEqual(result, {"content": "written"})
        self.assertEqual(
            (self.workspace / "skills/diagnose.md").read_text(encoding="utf-8"),
            "allowed\n",
        )
        self.assertFalse(self.guard_log.exists())

    def test_formal_iteration_has_no_guard_without_worker_environment(self):
        @enforce_retired_leaf_boundary
        def edit_system_prompt():
            (self.workspace / "systemprompt.md").write_text(
                "formal change\n",
                encoding="utf-8",
            )
            return {"content": "written"}

        clean_environment = dict(self.environment)
        clean_environment[BLOCKED_LEAVES_ENV] = ""
        with patch.dict(os.environ, clean_environment, clear=False):
            result = edit_system_prompt()

        self.assertEqual(result, {"content": "written"})
        self.assertEqual(
            (self.workspace / "systemprompt.md").read_text(encoding="utf-8"),
            "formal change\n",
        )


if __name__ == "__main__":
    unittest.main()
