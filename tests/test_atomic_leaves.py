import tempfile
import unittest
from pathlib import Path

from evolution_strategies import (
    BoundaryViolation,
    ComponentKind,
    LeafMutability,
    assert_only_allowed_leaf_changes,
    build_fixed_leaf_schema,
    build_probe_units,
    creation_leaf_id,
    dependency_closed_leaf_ids,
    diff_leaf_indexes,
    index_workspace,
)


class AtomicLeafIndexTests(unittest.TestCase):
    def test_registered_creation_probe_units_include_agent_registration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            root.joinpath("code_agent.yaml").write_text(
                "type: nexau\n"
                "middlewares: []\n"
                "skills: []\n"
                "sub_agents: []\n",
                encoding="utf-8",
            )
            leaves = build_fixed_leaf_schema(root)
            units = {
                unit.unit_id: unit
                for unit in build_probe_units(leaves, seed="20260813")
            }

            expected = {
                "middleware": "$.middlewares",
                "skills": "$.skills",
                "sub_agents": "$.sub_agents",
            }
            for component_name, selector in expected.items():
                unit = units[f"probe_unit:{component_name}_creation"]
                self.assertEqual(
                    set(unit.member_leaf_ids),
                    {
                        f"create:{component_name}",
                        f"system_rules:code_agent.yaml#{selector}",
                    },
                )

    def test_registered_creation_dependency_closure_is_automatic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            root.joinpath("code_agent.yaml").write_text(
                "type: nexau\nmiddlewares: []\nskills: []\nsub_agents: []\n",
                encoding="utf-8",
            )
            leaves = build_fixed_leaf_schema(root)

            for component, selector in (
                (ComponentKind.MIDDLEWARE, "$.middlewares"),
                (ComponentKind.SKILLS, "$.skills"),
                (ComponentKind.SUB_AGENTS, "$.sub_agents"),
            ):
                create_id = creation_leaf_id(component)
                self.assertEqual(
                    dependency_closed_leaf_ids([create_id], leaves),
                    {
                        create_id,
                        f"system_rules:code_agent.yaml#{selector}",
                    },
                )

    def test_tool_creation_probe_unit_closes_required_runtime_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            root.joinpath("code_agent.yaml").write_text(
                "type: nexau\ntools: []\n", encoding="utf-8"
            )
            tools = root / "tools"
            tools.mkdir()
            tools.joinpath("run.py").write_text(
                "def run(command):\n    return command\n", encoding="utf-8"
            )
            leaves = build_fixed_leaf_schema(root)

            units = {
                unit.unit_id: unit
                for unit in build_probe_units(leaves, seed="20260813")
            }

            self.assertEqual(
                units["probe_unit:tool_creation"].member_leaf_ids,
                (
                    "create:tool_descriptions",
                    "create:tool_implementations",
                    "system_rules:code_agent.yaml#$.tools",
                ),
            )

    def test_dependency_closure_does_not_expand_unrelated_leaf(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            root.joinpath("code_agent.yaml").write_text(
                "type: nexau\ntools: []\n", encoding="utf-8"
            )
            tools = root / "tools"
            tools.mkdir()
            tools.joinpath("run.py").write_text(
                "def run(command):\n    return command\n", encoding="utf-8"
            )
            leaves = build_fixed_leaf_schema(root)
            leaf_id = "tool_implementations:tools/run.py#run"

            self.assertIn(leaf_id, leaves)
            self.assertEqual(
                dependency_closed_leaf_ids([leaf_id], leaves),
                {leaf_id},
            )
            self.assertEqual(
                dependency_closed_leaf_ids(
                    [creation_leaf_id(ComponentKind.TOOL_IMPLEMENTATIONS)],
                    leaves,
                ),
                {
                    "create:tool_descriptions",
                    "create:tool_implementations",
                    "system_rules:code_agent.yaml#$.tools",
                },
            )

    def test_indexes_short_term_memory_policy_as_evolvable_component(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ShortTermMEMORY.md").write_text(
                "# Working state\n\nCurrent hypothesis: inspect the trace.\n",
                encoding="utf-8",
            )
            (root / "LongTermMEMORY.md").write_text(
                "# Durable lessons\n\nAlways verify the final artifact.\n",
                encoding="utf-8",
            )

            leaves = index_workspace(root)
            components_by_path = {
                leaf.locator.path: leaf.component for leaf in leaves.values()
            }
            mutability_by_path = {
                leaf.locator.path: leaf.mutability for leaf in leaves.values()
            }

            self.assertEqual(
                components_by_path["ShortTermMEMORY.md"],
                ComponentKind.SHORT_TERM_MEMORY,
            )
            self.assertEqual(
                components_by_path["LongTermMEMORY.md"],
                ComponentKind.LONG_TERM_MEMORY,
            )
            self.assertEqual(
                mutability_by_path["ShortTermMEMORY.md"],
                LeafMutability.EVOLVABLE,
            )
            self.assertEqual(
                mutability_by_path["LongTermMEMORY.md"],
                LeafMutability.EVOLVABLE,
            )

    def test_short_term_memory_policy_is_an_evolvable_boundary_leaf(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ShortTermMEMORY.md").write_text(
                "<!-- che-leaf: short_term_memory.recall_policy -->\n"
                "Recall working memory before choosing the next ReAct action.\n"
                "<!-- /che-leaf -->\n",
                encoding="utf-8",
            )
            leaves = index_workspace(root)
            policy = leaves["short_term_memory.recall_policy"]
            self.assertEqual(policy.component, ComponentKind.SHORT_TERM_MEMORY)
            self.assertEqual(policy.mutability, LeafMutability.EVOLVABLE)

    def test_indexes_structural_leaves_across_asset_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "systemprompt.md").write_text(
                "Solve the task.\n\n- Verify before finishing.\n", encoding="utf-8"
            )
            descriptions = root / "tool_descriptions"
            descriptions.mkdir()
            (descriptions / "run.tool.yaml").write_text(
                """type: tool
name: run
description: Execute a command.
input_schema:
  type: object
  properties:
    command:
      type: string
      description: Command to execute.
  required: [command]
""",
                encoding="utf-8",
            )
            tools = root / "tools"
            tools.mkdir()
            (tools / "run.py").write_text(
                "def validate(value):\n    return bool(value)\n\n"
                "def run(command):\n    return command\n",
                encoding="utf-8",
            )

            leaves = index_workspace(root)

            selectors = {(leaf.component.value, leaf.locator.selector) for leaf in leaves.values()}
            self.assertIn(("system_rules", "root"), selectors)
            self.assertIn(("tool_descriptions", "$.input_schema"), selectors)
            yaml_leaves = {
                leaf.locator.selector: leaf
                for leaf in leaves.values()
                if leaf.component == ComponentKind.TOOL_DESCRIPTIONS
            }
            self.assertEqual(
                yaml_leaves["$.description"].mutability,
                LeafMutability.EVOLVABLE,
            )
            self.assertEqual(
                yaml_leaves["$.input_schema"].mutability,
                LeafMutability.EVOLVABLE,
            )
            self.assertEqual(
                yaml_leaves["$.name"].mutability,
                LeafMutability.STRUCTURAL,
            )
            self.assertEqual(
                yaml_leaves["$.type"].mutability,
                LeafMutability.STRUCTURAL,
            )
            self.assertIn(("tool_implementations", "validate"), selectors)
            self.assertIn(("tool_implementations", "run"), selectors)

    def test_empty_actor_registration_slots_are_evolvable_leaves(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "code_agent.yaml").write_text(
                "type: agent\n"
                "middlewares: []\n"
                "skills: []\n"
                "sub_agents: []\n"
                "stop_tools: []\n"
                "tracers: []\n",
                encoding="utf-8",
            )

            leaves = index_workspace(root)
            by_selector = {
                leaf.locator.selector: leaf for leaf in leaves.values()
            }

            for selector in (
                "$.middlewares",
                "$.skills",
                "$.sub_agents",
                "$.stop_tools",
            ):
                self.assertEqual(
                    by_selector[selector].mutability,
                    LeafMutability.EVOLVABLE,
                )
            self.assertEqual(
                by_selector["$.tracers"].mutability,
                LeafMutability.STRUCTURAL,
            )

    def test_python_symbol_diff_only_reports_modified_leaf(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = root / "tools"
            tools.mkdir()
            module = tools / "sample.py"
            module.write_text(
                "def first():\n    return 1\n\ndef second():\n    return 2\n",
                encoding="utf-8",
            )
            before = index_workspace(root)
            module.write_text(
                "def first():\n    return 3\n\ndef second():\n    return 2\n",
                encoding="utf-8",
            )
            after = index_workspace(root)
            changes = diff_leaf_indexes(before, after)
            self.assertEqual(len(changes), 1)
            self.assertTrue(changes[0].leaf_id.endswith("#first"))

    def test_python_module_and_full_class_contract_are_indexed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = root / "tools"
            tools.mkdir()
            module = tools / "sample.py"
            module.write_text(
                "import os\n\nTIMEOUT = 10\n\n"
                "class Runner:\n"
                "    mode = 'safe'\n\n"
                "    def run(self):\n"
                "        return self.mode\n\n"
                "    retries = 2\n",
                encoding="utf-8",
            )
            before = index_workspace(root)
            selectors = {leaf.locator.selector for leaf in before.values()}
            self.assertIn("module_contract", selectors)
            self.assertIn("Runner", selectors)
            self.assertNotIn("Runner.run", selectors)

            module.write_text(
                "import os\n\nTIMEOUT = 10\n\n"
                "class Runner:\n"
                "    mode = 'safe'\n\n"
                "    def run(self):\n"
                "        return self.mode\n\n"
                "    retries = 3\n",
                encoding="utf-8",
            )
            changes = diff_leaf_indexes(before, index_workspace(root))
            self.assertEqual([change.leaf_id for change in changes], [
                "tool_implementations:tools/sample.py#Runner"
            ])

    def test_python_evolvable_leaf_ranges_do_not_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = root / "tools"
            tools.mkdir()
            (tools / "sample.py").write_text(
                "import os\n\nTIMEOUT = 10\n\n"
                "def first():\n    return 1\n\n"
                "AFTER_FIRST = True\n\n"
                "def second():\n    return 2\n",
                encoding="utf-8",
            )

            leaves = [
                leaf
                for leaf in index_workspace(root).values()
                if leaf.locator.path == "tools/sample.py"
                and leaf.mutability == LeafMutability.EVOLVABLE
            ]
            ranges = sorted(
                (
                    leaf.locator.start_line,
                    leaf.locator.end_line,
                    leaf.locator.selector,
                )
                for leaf in leaves
            )

            self.assertIn((1, 3, "module_contract"), ranges)
            self.assertIn((8, 8, "module_contract.2"), ranges)
            for (_, previous_end, _), (next_start, _, _) in zip(
                ranges, ranges[1:]
            ):
                self.assertLess(previous_end, next_start)

    def test_python_symbol_remainder_with_explicit_child_is_structural(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = root / "tools"
            tools.mkdir()
            (tools / "sample.py").write_text(
                "def run(value):\n"
                "    # che-leaf: tool.run.guard\n"
                "    if not value:\n"
                "        return None\n"
                "    # /che-leaf\n"
                "    return value\n",
                encoding="utf-8",
            )

            leaves = index_workspace(root)
            remainder = next(
                leaf
                for leaf in leaves.values()
                if leaf.locator.selector == "run.remainder"
            )

            self.assertIn("tool.run.guard", leaves)
            self.assertEqual(remainder.mutability, LeafMutability.STRUCTURAL)

    def test_yaml_explicit_leaf_does_not_duplicate_automatic_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            descriptions = root / "tool_descriptions"
            descriptions.mkdir()
            target = descriptions / "run.tool.yaml"
            target.write_text(
                "name: run\n"
                "# che-leaf: tool.run.timeout_contract\n"
                "timeout:\n"
                "  type: integer\n"
                "  default: 30\n"
                "# /che-leaf\n",
                encoding="utf-8",
            )
            before = index_workspace(root)
            self.assertIn("tool.run.timeout_contract", before)
            self.assertFalse(
                any(leaf.locator.selector == "$.timeout" for leaf in before.values())
            )

            target.write_text(
                "name: run\n"
                "# che-leaf: tool.run.timeout_contract\n"
                "timeout:\n"
                "  type: integer\n"
                "  default: 60\n"
                "# /che-leaf\n",
                encoding="utf-8",
            )
            changes = diff_leaf_indexes(before, index_workspace(root))
            self.assertEqual(
                [change.leaf_id for change in changes],
                ["tool.run.timeout_contract"],
            )

    def test_yaml_description_marker_keeps_schema_remainder_addressable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            descriptions = root / "tool_descriptions"
            descriptions.mkdir()
            target = descriptions / "run.tool.yaml"
            baseline = (
                "type: tool\nname: run\ninput_schema:\n  type: object\n"
                "  properties:\n    command:\n      type: string\n"
                "      # che-leaf: tool.run.command_guidance\n"
                "      description: Safe command.\n"
                "      # /che-leaf\n"
            )
            target.write_text(baseline, encoding="utf-8")
            before = index_workspace(root)
            self.assertIn("tool.run.command_guidance", before)
            remainder = next(
                leaf
                for leaf in before.values()
                if leaf.locator.selector == "unmarked"
            )
            self.assertEqual(remainder.locator.kind, "file_remainder")
            self.assertEqual(remainder.mutability, LeafMutability.STRUCTURAL)

            target.write_text(
                baseline.replace("type: string", "type: integer"),
                encoding="utf-8",
            )
            changes = diff_leaf_indexes(before, index_workspace(root))
            self.assertEqual(len(changes), 1)
            self.assertNotEqual(changes[0].leaf_id, "tool.run.command_guidance")

    def test_markdown_preserves_cjk_headings_and_fenced_code_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "systemprompt.md").write_text(
                "# 验证流程\n\n"
                "执行以下检查。\n\n"
                "```python\n"
                "# 这里不是标题\n\n"
                "- 这里也不是列表叶子\n"
                "```\n",
                encoding="utf-8",
            )
            leaves = index_workspace(root)
            selectors = {leaf.locator.selector: leaf for leaf in leaves.values()}
            self.assertEqual(set(selectors), {"验证流程"})
            self.assertEqual(selectors["验证流程"].leaf_type, "markdown_section")

    def test_markdown_explicit_and_structural_leaves_can_coexist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "systemprompt.md").write_text(
                "# Workflow\n\n"
                "Read the task.\n\n"
                "<!-- che-leaf: system_rule.verify -->\n"
                "Verify the result.\n"
                "<!-- /che-leaf -->\n\n"
                "Report concise evidence.\n",
                encoding="utf-8",
            )
            leaves = index_workspace(root)
            selectors = {leaf.locator.selector for leaf in leaves.values()}
            self.assertIn("system_rule.verify", leaves)
            self.assertEqual(selectors, {"system_rule.verify", "unmarked"})
            self.assertEqual(
                next(
                    leaf.mutability
                    for leaf in leaves.values()
                    if leaf.locator.selector == "unmarked"
                ),
                LeafMutability.STRUCTURAL,
            )

    def test_playbook_is_not_a_boundary_asset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "playbook.md").write_text(
                "# ACE only\n\nA reproduced playbook rule.\n",
                encoding="utf-8",
            )
            (root / "LongTermMEMORY.md").write_text(
                "# CHE memory\n\nA durable learned rule.\n",
                encoding="utf-8",
            )

            leaves = index_workspace(root)

            self.assertFalse(
                any(leaf.locator.path == "playbook.md" for leaf in leaves.values())
            )
            self.assertTrue(
                any(
                    leaf.locator.path == "LongTermMEMORY.md"
                    for leaf in leaves.values()
                )
            )

    def test_explicit_marker_is_stable_and_enforceable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            middleware = root / "middleware"
            middleware.mkdir()
            module = middleware / "guard.py"
            module.write_text(
                "# che-leaf: middleware.guard.threshold\n"
                "THRESHOLD = 10\n"
                "# /che-leaf\n",
                encoding="utf-8",
            )
            before = index_workspace(root)
            module.write_text(
                "\n"
                "# che-leaf: middleware.guard.threshold\n"
                "THRESHOLD = 20\n"
                "# /che-leaf\n",
                encoding="utf-8",
            )
            after = index_workspace(root)
            changes = assert_only_allowed_leaf_changes(
                before, after, {"middleware.guard.threshold"}
            )
            self.assertEqual(
                [change.leaf_id for change in changes],
                ["middleware.guard.threshold"],
            )
            with self.assertRaises(BoundaryViolation):
                assert_only_allowed_leaf_changes(before, after, set())


if __name__ == "__main__":
    unittest.main()
