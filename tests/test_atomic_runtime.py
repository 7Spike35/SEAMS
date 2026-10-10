import json
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evolution_strategies import (
    AtomicEvolutionRuntime,
    ComponentKind,
    EvolutionDecision,
    creation_leaf_id,
)


class AtomicEvolutionRuntimeTests(unittest.TestCase):
    def _selected_registered_creation_runtime(
        self,
        exp_dir: Path,
        snapshot: Path,
        component: ComponentKind,
    ) -> tuple[AtomicEvolutionRuntime, dict]:
        config = self._dynamic_config()
        config["experiment"] = {"same_iteration_validation": True}
        config["evolution_control"]["dynamic_boundary"].update(
            {
                "initial_boundary": {
                    "mode": "selected",
                    "selection": {
                        "exploration_target_fraction": 1.0,
                        "probe_unit_ids": [
                            f"probe_unit:{component.value}_creation"
                        ],
                    },
                },
                "seed": {
                    "random_seed": "registered-create",
                    "include_long_term_memory": False,
                    "include_memory_policies": False,
                    "include_conservative_tool_guidance": False,
                },
            }
        )
        runtime = AtomicEvolutionRuntime(config, exp_dir)
        leaves = runtime.index_snapshot(snapshot.parent, snapshot, iteration=1)
        return runtime, leaves

    def test_create_middleware_probe_accepts_asset_and_registration(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            snapshot = exp_dir / "runs" / "iteration_001" / "input" / "workspace"
            workspace = exp_dir / "workspace"
            snapshot.mkdir(parents=True)
            workspace.mkdir()
            baseline = "type: nexau\nmiddlewares: []\n"
            snapshot.joinpath("code_agent.yaml").write_text(
                baseline, encoding="utf-8"
            )
            workspace.joinpath("code_agent.yaml").write_text(
                "type: nexau\n"
                "middlewares:\n"
                "  - import: middlewares.guard:Guard\n",
                encoding="utf-8",
            )
            package = workspace / "middlewares"
            package.mkdir()
            package.joinpath("guard.py").write_text(
                "class Guard:\n    pass\n", encoding="utf-8"
            )
            runtime, _ = self._selected_registered_creation_runtime(
                exp_dir, snapshot, ComponentKind.MIDDLEWARE
            )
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
                set(registration.leaf_ids),
                {
                    "create:middleware",
                    "system_rules:code_agent.yaml#$.middlewares",
                },
            )

    def test_partial_registered_creation_probe_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            snapshot = exp_dir / "runs" / "iteration_001" / "input" / "workspace"
            workspace = exp_dir / "workspace"
            snapshot.mkdir(parents=True)
            workspace.mkdir()
            baseline = "type: nexau\nskills: []\n"
            snapshot.joinpath("code_agent.yaml").write_text(
                baseline, encoding="utf-8"
            )
            workspace.joinpath("code_agent.yaml").write_text(
                baseline, encoding="utf-8"
            )
            skill_dir = workspace / "skills" / "new_skill"
            skill_dir.mkdir(parents=True)
            skill_dir.joinpath("SKILL.md").write_text(
                "# New skill\n", encoding="utf-8"
            )
            runtime, _ = self._selected_registered_creation_runtime(
                exp_dir, snapshot, ComponentKind.SKILLS
            )
            runtime.controller.bootstrap_champion(1, {"pass_rate": 0.0})

            registration = runtime.register_produced_candidate(
                iteration=1,
                stats={"pass_rate": 0.0, "task_results": {}},
                snapshot_dir=snapshot,
                workspace_dir=workspace,
            )

            self.assertTrue(registration.restored)
            self.assertEqual(registration.status, "rolled_back")
            self.assertIn(
                "Incomplete dependency-closed creation probe unit",
                registration.reason,
            )

    def _selected_tool_creation_runtime(
        self, exp_dir: Path, snapshot: Path
    ) -> tuple[AtomicEvolutionRuntime, dict]:
        config = self._dynamic_config()
        config["experiment"] = {"same_iteration_validation": True}
        config["evolution_control"]["dynamic_boundary"].update(
            {
                "initial_boundary": {
                    "mode": "selected",
                    "selection": {
                        "exploration_target_fraction": 1.0,
                        "exploration_frontier_size": 1,
                    },
                },
                "seed": {
                    "random_seed": "2",
                    "include_long_term_memory": False,
                    "include_memory_policies": False,
                    "include_conservative_tool_guidance": False,
                },
            }
        )
        runtime = AtomicEvolutionRuntime(config, exp_dir)
        leaves = runtime.index_snapshot(snapshot.parent, snapshot, iteration=1)
        return runtime, leaves

    def test_dependency_closed_tool_creation_registers_runnable_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            snapshot = exp_dir / "runs" / "iteration_001" / "input" / "workspace"
            workspace = exp_dir / "workspace"
            snapshot.mkdir(parents=True)
            workspace.mkdir()
            baseline = "type: nexau\ntools: []\n"
            snapshot.joinpath("code_agent.yaml").write_text(
                baseline, encoding="utf-8"
            )
            workspace.joinpath("code_agent.yaml").write_text(
                "type: nexau\n"
                "tools:\n"
                "  - name: new_tool\n"
                "    yaml_path: ./tool_descriptions/new_tool.tool.yaml\n"
                "    binding: tools.new_tool:new_tool\n",
                encoding="utf-8",
            )
            workspace.joinpath("tools").mkdir()
            implementation = workspace / "tools" / "new_tool.py"
            implementation.write_text(
                "def new_tool(value='ok'):\n    return value\n", encoding="utf-8"
            )
            workspace.joinpath("tool_descriptions").mkdir()
            workspace.joinpath(
                "tool_descriptions/new_tool.tool.yaml"
            ).write_text(
                "type: function\n"
                "name: new_tool\n"
                "description: Return the supplied value.\n",
                encoding="utf-8",
            )
            runtime, _ = self._selected_tool_creation_runtime(
                exp_dir, snapshot
            )
            runtime.controller.bootstrap_champion(1, {"pass_rate": 0.0})

            registration = runtime.register_produced_candidate(
                iteration=1,
                stats={"pass_rate": 0.0, "task_results": {}},
                snapshot_dir=snapshot,
                workspace_dir=workspace,
            )
            module_spec = importlib.util.spec_from_file_location(
                "created_new_tool", implementation
            )
            self.assertIsNotNone(module_spec)
            module = importlib.util.module_from_spec(module_spec)
            assert module_spec.loader is not None
            module_spec.loader.exec_module(module)

            self.assertEqual(module.new_tool("ready"), "ready")
            self.assertFalse(registration.restored)
            self.assertEqual(registration.status, "challenger")
            self.assertEqual(
                set(registration.leaf_ids),
                {
                    "create:tool_descriptions",
                    "create:tool_implementations",
                    "system_rules:code_agent.yaml#$.tools",
                },
            )

    def test_partial_tool_creation_is_rejected_without_testing_probe_unit(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            snapshot = exp_dir / "runs" / "iteration_001" / "input" / "workspace"
            workspace = exp_dir / "workspace"
            snapshot.mkdir(parents=True)
            workspace.mkdir()
            snapshot.joinpath("code_agent.yaml").write_text(
                "type: nexau\ntools: []\n", encoding="utf-8"
            )
            workspace.joinpath("code_agent.yaml").write_text(
                "type: nexau\ntools: []\n", encoding="utf-8"
            )
            workspace.joinpath("tools").mkdir()
            workspace.joinpath("tools/new_tool.py").write_text(
                "def new_tool():\n    return True\n", encoding="utf-8"
            )
            runtime, _ = self._selected_tool_creation_runtime(
                exp_dir, snapshot
            )
            runtime.controller.bootstrap_champion(1, {"pass_rate": 0.0})

            registration = runtime.register_produced_candidate(
                iteration=1,
                stats={"pass_rate": 0.0, "task_results": {}},
                snapshot_dir=snapshot,
                workspace_dir=workspace,
            )

            self.assertTrue(registration.restored)
            self.assertEqual(registration.status, "rolled_back")
            self.assertIn(
                "incomplete dependency-closed creation probe unit",
                registration.reason.lower(),
            )
            self.assertEqual(
                runtime.dynamic_boundary.state[
                    "exploration_tested_probe_unit_ids"
                ],
                [],
            )

    def test_selected_initial_boundary_requires_same_iteration_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self._dynamic_config()
            config["evolution_control"]["dynamic_boundary"].update(
                {
                    "initial_boundary": {
                        "mode": "selected",
                        "selection": {"exploration_target_fraction": 1.0},
                    }
                }
            )
            with self.assertRaisesRegex(ValueError, "same_iteration_validation"):
                AtomicEvolutionRuntime(config, Path(tmp))

    def test_discard_initial_boundary_probe_restores_iteration_one_h0(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            snapshot = exp_dir / "runs" / "iteration_001" / "input" / "workspace"
            workspace = exp_dir / "workspace"
            snapshot.mkdir(parents=True)
            workspace.mkdir()
            snapshot.joinpath("systemprompt.md").write_text(
                "immutable H0\n", encoding="utf-8"
            )
            workspace.joinpath("systemprompt.md").write_text(
                "probe mutation\n", encoding="utf-8"
            )
            config = self._dynamic_config()
            config["experiment"] = {"same_iteration_validation": True}
            config["evolution_control"]["dynamic_boundary"].update(
                {
                    "initial_boundary": {
                        "mode": "selected",
                        "selection": {"exploration_target_fraction": 1.0},
                    }
                }
            )
            runtime = AtomicEvolutionRuntime(config, exp_dir)
            runtime.controller.bootstrap_champion(1, {"pass_rate": 0.4})

            message = runtime.discard_initial_boundary_probe(
                iteration=2,
                workspace_dir=workspace,
                baseline_stats={"pass_rate": 0.4},
            )

            self.assertIn("restored immutable", message)
            self.assertEqual(
                workspace.joinpath("systemprompt.md").read_text(encoding="utf-8"),
                "immutable H0\n",
            )

    @staticmethod
    def _dynamic_config() -> dict:
        return {
            "evolution_strategy": {"type": "full"},
            "evolution_control": {
                "enabled": True,
                "dynamic_boundary": {"enabled": True},
                "stability": {
                    "enabled": True,
                    "auto_rollback": True,
                    "require_leaf_targets": True,
                    "max_leaf_changes": None,
                },
            },
        }

    def test_agent_inventory_uses_fixed_schema_and_creation_atoms(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            input_dir = exp_dir / "runs" / "iteration_001" / "input"
            snapshot = input_dir / "workspace"
            snapshot.mkdir(parents=True)
            snapshot.joinpath("playbook.md").write_text(
                "# ACE only\n", encoding="utf-8"
            )
            snapshot.joinpath("systemprompt.md").write_text(
                "Act carefully.\n", encoding="utf-8"
            )
            snapshot.joinpath("code_agent.yaml").write_text(
                "type: nexau\ntools: []\n", encoding="utf-8"
            )
            runtime = AtomicEvolutionRuntime(
                {
                    "evolution_control": {
                        "enabled": True,
                    }
                },
                exp_dir,
            )

            internal = runtime.index_snapshot(input_dir, snapshot, iteration=1)
            inventory = json.loads(
                input_dir.joinpath("atomic_leaves.json").read_text(encoding="utf-8")
            )

            self.assertEqual(inventory["version"], "0.5")
            inventory_ids = {leaf["leaf_id"] for leaf in inventory["leaves"]}
            self.assertIn("system_rules:systemprompt.md#root", inventory_ids)
            self.assertIn("system_rules:code_agent.yaml#$.tools", inventory_ids)
            self.assertIn("create:tool_implementations", inventory_ids)
            self.assertEqual(
                len([leaf_id for leaf_id in inventory_ids if leaf_id.startswith("create:")]),
                8,
            )
            self.assertTrue(
                any(
                    leaf.locator.path == "code_agent.yaml"
                    and leaf.mutability.value == "evolvable"
                    for leaf in internal.values()
                )
            )
            self.assertTrue(exp_dir.joinpath("atomic_leaf_schema.json").exists())
            self.assertFalse(
                any(leaf.locator.path == "playbook.md" for leaf in internal.values())
            )

    def test_leaf_schema_does_not_resplit_after_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            first_input = exp_dir / "runs" / "iteration_001" / "input"
            first = first_input / "workspace"
            second_input = exp_dir / "runs" / "iteration_002" / "input"
            second = second_input / "workspace"
            first.mkdir(parents=True)
            second.mkdir(parents=True)
            first.joinpath("systemprompt.md").write_text("Be safe.\n", encoding="utf-8")
            second.joinpath("systemprompt.md").write_text("Be safe.\n", encoding="utf-8")
            second.joinpath("tools").mkdir()
            second.joinpath("tools/new_tool.py").write_text(
                "def new_tool():\n    return True\n", encoding="utf-8"
            )
            runtime = AtomicEvolutionRuntime(self._dynamic_config(), exp_dir)

            first_leaves = runtime.index_snapshot(first_input, first, iteration=1)
            runtime.dynamic_boundary.state["active_leaf_ids"] = [
                "tool_implementations:tools/new_tool.py#new_tool"
            ]
            runtime.dynamic_boundary._save()
            second_leaves = runtime.index_snapshot(second_input, second, iteration=2)

            self.assertEqual(set(first_leaves), set(second_leaves))
            self.assertFalse(any("new_tool.py" in leaf_id for leaf_id in second_leaves))
            self.assertIn("create:tool_implementations", second_leaves)
            self.assertIn(
                "create:tool_implementations",
                runtime.dynamic_boundary.global_editable_leaf_ids,
            )

    def test_boundary_query_context_embeds_frozen_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            input_dir = exp_dir / "runs" / "iteration_001" / "input"
            snapshot = input_dir / "workspace"
            snapshot.mkdir(parents=True)
            snapshot.joinpath("systemprompt.md").write_text(
                "Be safe.\n", encoding="utf-8"
            )
            runtime = AtomicEvolutionRuntime(self._dynamic_config(), exp_dir)
            leaves = runtime.index_snapshot(input_dir, snapshot, iteration=1)
            context = runtime.modification_boundary_context(leaves)

            self.assertIsNotNone(context)
            active_ids = {item["leaf_id"] for item in context["active"]}
            probationary_ids = {
                item["leaf_id"] for item in context["probationary"]
            }
            frozen_ids = {item["leaf_id"] for item in context["frozen"]}
            evolvable_ids = {
                leaf_id
                for leaf_id, leaf in leaves.items()
                if leaf.mutability.value == "evolvable"
            }
            self.assertTrue(active_ids)
            self.assertTrue(active_ids.isdisjoint(frozen_ids))
            self.assertTrue(probationary_ids.isdisjoint(frozen_ids))
            self.assertEqual(
                active_ids | probationary_ids | frozen_ids, evolvable_ids
            )
            self.assertEqual(len(frozen_ids), context["frozen_count"])

    def test_create_atom_authorizes_new_file_and_owns_its_diff(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            input_dir = exp_dir / "runs" / "iteration_001" / "input"
            snapshot = input_dir / "workspace"
            workspace = exp_dir / "workspace"
            snapshot.mkdir(parents=True)
            workspace.mkdir()
            snapshot.joinpath("systemprompt.md").write_text("Be safe.\n", encoding="utf-8")
            workspace.joinpath("systemprompt.md").write_text("Be safe.\n", encoding="utf-8")
            runtime = AtomicEvolutionRuntime(self._dynamic_config(), exp_dir)
            leaves = runtime.index_snapshot(input_dir, snapshot, iteration=1)
            create_id = creation_leaf_id(ComponentKind.TOOL_IMPLEMENTATIONS)
            runtime.dynamic_boundary.admit_agent_expansion_leaves(
                iteration=1,
                leaf_ids=[create_id],
                reason="A new tool is required",
                leaves=leaves,
                evaluation_role="stream",
            )
            workspace.joinpath("tools").mkdir()
            workspace.joinpath("tools/new_tool.py").write_text(
                "def new_tool():\n    return True\n", encoding="utf-8"
            )
            runtime.controller.bootstrap_champion(1, {"pass_rate": 0.0})

            registration = runtime.register_produced_candidate(
                iteration=1,
                stats={"pass_rate": 0.0, "task_results": {}},
                snapshot_dir=snapshot,
                workspace_dir=workspace,
            )

            self.assertEqual(registration.status, "challenger")
            self.assertEqual(registration.leaf_ids, [create_id])
            self.assertFalse(registration.restored)
            manifest = json.loads(exp_dir.joinpath("change_manifest.json").read_text())
            mutation = manifest["changes"][0]["atomic_mutations"][0]
            self.assertEqual(mutation["leaf_id"], create_id)
            self.assertEqual(mutation["kind"], "added")

    def test_created_runtime_asset_and_registration_form_one_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            input_dir = exp_dir / "runs" / "iteration_001" / "input"
            snapshot = input_dir / "workspace"
            workspace = exp_dir / "workspace"
            snapshot.mkdir(parents=True)
            workspace.mkdir()
            baseline_config = "type: nexau\nmiddlewares: []\n"
            snapshot.joinpath("code_agent.yaml").write_text(
                baseline_config, encoding="utf-8"
            )
            workspace.joinpath("code_agent.yaml").write_text(
                baseline_config, encoding="utf-8"
            )
            runtime = AtomicEvolutionRuntime(self._dynamic_config(), exp_dir)
            leaves = runtime.index_snapshot(input_dir, snapshot, iteration=1)
            create_id = creation_leaf_id(ComponentKind.MIDDLEWARE)
            registration_id = "system_rules:code_agent.yaml#$.middlewares"
            runtime.dynamic_boundary.admit_agent_expansion_leaves(
                iteration=1,
                leaf_ids=[create_id, registration_id],
                reason="A created middleware must also be registered",
                leaves=leaves,
                evaluation_role="stream",
            )

            workspace.joinpath("middleware").mkdir()
            workspace.joinpath("middleware/new_guard.py").write_text(
                "class NewGuard:\n    pass\n", encoding="utf-8"
            )
            workspace.joinpath("code_agent.yaml").write_text(
                "type: nexau\n"
                "middlewares:\n"
                "  - import: middleware.new_guard:NewGuard\n",
                encoding="utf-8",
            )
            runtime.controller.bootstrap_champion(1, {"pass_rate": 0.0})

            registration = runtime.register_produced_candidate(
                iteration=1,
                stats={"pass_rate": 0.0, "task_results": {}},
                snapshot_dir=snapshot,
                workspace_dir=workspace,
            )

            self.assertEqual(registration.status, "challenger")
            self.assertEqual(
                registration.leaf_ids,
                sorted([create_id, registration_id]),
            )
            self.assertFalse(registration.restored)

    def test_create_middleware_owns_plural_package_and_multiple_new_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            input_dir = exp_dir / "runs" / "iteration_001" / "input"
            snapshot = input_dir / "workspace"
            workspace = exp_dir / "workspace"
            snapshot.mkdir(parents=True)
            workspace.mkdir()
            baseline_config = "type: nexau\nmiddlewares: []\n"
            for root in (snapshot, workspace):
                root.joinpath("code_agent.yaml").write_text(
                    baseline_config, encoding="utf-8"
                )
            runtime = AtomicEvolutionRuntime(self._dynamic_config(), exp_dir)
            leaves = runtime.index_snapshot(input_dir, snapshot, iteration=1)
            create_id = creation_leaf_id(ComponentKind.MIDDLEWARE)
            registration_id = "system_rules:code_agent.yaml#$.middlewares"
            runtime.dynamic_boundary.admit_agent_expansion_leaves(
                iteration=1,
                leaf_ids=[create_id, registration_id],
                reason="A middleware package needs implementation and registration",
                leaves=leaves,
                evaluation_role="stream",
            )

            package = workspace / "middlewares"
            package.mkdir()
            package.joinpath("__init__.py").write_text(
                "from .efficiency import EfficiencyMiddleware\n", encoding="utf-8"
            )
            package.joinpath("efficiency.py").write_text(
                "class EfficiencyMiddleware:\n    pass\n", encoding="utf-8"
            )
            workspace.joinpath("code_agent.yaml").write_text(
                "type: nexau\n"
                "middlewares:\n"
                "  - import: middlewares.efficiency:EfficiencyMiddleware\n",
                encoding="utf-8",
            )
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
                registration.leaf_ids, sorted([create_id, registration_id])
            )
            manifest = json.loads(exp_dir.joinpath("change_manifest.json").read_text())
            middleware_mutations = [
                mutation
                for change in manifest["changes"]
                for mutation in change["atomic_mutations"]
                if mutation["leaf_id"] == create_id
            ]
            self.assertEqual(len(middleware_mutations), 1)
            self.assertEqual(middleware_mutations[0]["kind"], "added")

    def test_create_middleware_does_not_authorize_unrelated_new_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            input_dir = exp_dir / "runs" / "iteration_001" / "input"
            snapshot = input_dir / "workspace"
            workspace = exp_dir / "workspace"
            snapshot.mkdir(parents=True)
            workspace.mkdir()
            for root in (snapshot, workspace):
                root.joinpath("systemprompt.md").write_text(
                    "Be safe.\n", encoding="utf-8"
                )
            runtime = AtomicEvolutionRuntime(self._dynamic_config(), exp_dir)
            leaves = runtime.index_snapshot(input_dir, snapshot, iteration=1)
            create_id = creation_leaf_id(ComponentKind.MIDDLEWARE)
            runtime.dynamic_boundary.admit_agent_expansion_leaves(
                iteration=1,
                leaf_ids=[create_id],
                reason="Create middleware only",
                leaves=leaves,
                evaluation_role="stream",
            )
            workspace.joinpath("middlewares").mkdir()
            workspace.joinpath("middlewares/guard.py").write_text(
                "class Guard:\n    pass\n", encoding="utf-8"
            )
            workspace.joinpath("tools").mkdir()
            workspace.joinpath("tools/not_allowed.py").write_text(
                "def not_allowed():\n    pass\n", encoding="utf-8"
            )
            runtime.controller.bootstrap_champion(1, {"pass_rate": 0.0})

            registration = runtime.register_produced_candidate(
                iteration=1,
                stats={"pass_rate": 0.0, "task_results": {}},
                snapshot_dir=snapshot,
                workspace_dir=workspace,
            )

            self.assertTrue(registration.restored)
            self.assertEqual(registration.status, "rolled_back")

    def test_new_tool_contract_can_admit_and_change_three_atoms_together(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            input_dir = exp_dir / "runs" / "iteration_001" / "input"
            snapshot = input_dir / "workspace"
            workspace = exp_dir / "workspace"
            snapshot.mkdir(parents=True)
            workspace.mkdir()
            base_config = "type: nexau\ntools: []\n"
            snapshot.joinpath("code_agent.yaml").write_text(
                base_config, encoding="utf-8"
            )
            workspace.joinpath("code_agent.yaml").write_text(
                "type: nexau\n"
                "tools:\n"
                "  - name: new_tool\n"
                "    yaml_path: ./tool_descriptions/new_tool.tool.yaml\n"
                "    binding: tools.new_tool:new_tool\n",
                encoding="utf-8",
            )
            config = self._dynamic_config()
            config["evolution_control"]["dynamic_boundary"][
                "max_expand_per_update"
            ] = 3
            runtime = AtomicEvolutionRuntime(config, exp_dir)
            leaves = runtime.index_snapshot(input_dir, snapshot, iteration=1)
            registration_leaf = "system_rules:code_agent.yaml#$.tools"
            create_description = creation_leaf_id(ComponentKind.TOOL_DESCRIPTIONS)
            create_implementation = creation_leaf_id(
                ComponentKind.TOOL_IMPLEMENTATIONS
            )
            requested = [
                create_description,
                create_implementation,
                registration_leaf,
            ]
            runtime.dynamic_boundary.admit_agent_expansion_leaves(
                iteration=1,
                leaf_ids=requested,
                reason="A tool needs description, implementation, and registration",
                leaves=leaves,
                evaluation_role="stream",
            )
            workspace.joinpath("tool_descriptions").mkdir()
            workspace.joinpath("tool_descriptions/new_tool.tool.yaml").write_text(
                "type: function\nname: new_tool\ndescription: Test tool\n",
                encoding="utf-8",
            )
            workspace.joinpath("tools").mkdir()
            workspace.joinpath("tools/new_tool.py").write_text(
                "def new_tool():\n    return True\n", encoding="utf-8"
            )
            runtime.controller.bootstrap_champion(1, {"pass_rate": 0.0})

            registration = runtime.register_produced_candidate(
                iteration=1,
                stats={"pass_rate": 0.0, "task_results": {}},
                snapshot_dir=snapshot,
                workspace_dir=workspace,
            )

            self.assertFalse(registration.restored)
            self.assertEqual(registration.status, "challenger")
            self.assertEqual(registration.leaf_ids, sorted(requested))

    def test_new_file_without_create_atom_is_rolled_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            input_dir = exp_dir / "runs" / "iteration_001" / "input"
            snapshot = input_dir / "workspace"
            workspace = exp_dir / "workspace"
            snapshot.mkdir(parents=True)
            workspace.mkdir()
            snapshot.joinpath("systemprompt.md").write_text("Be safe.\n", encoding="utf-8")
            workspace.joinpath("systemprompt.md").write_text("Be safe.\n", encoding="utf-8")
            runtime = AtomicEvolutionRuntime(self._dynamic_config(), exp_dir)
            runtime.index_snapshot(input_dir, snapshot, iteration=1)
            workspace.joinpath("tools").mkdir()
            workspace.joinpath("tools/new_tool.py").write_text(
                "def new_tool():\n    return True\n", encoding="utf-8"
            )
            runtime.controller.bootstrap_champion(1, {"pass_rate": 0.0})

            registration = runtime.register_produced_candidate(
                iteration=1,
                stats={"pass_rate": 0.0, "task_results": {}},
                snapshot_dir=snapshot,
                workspace_dir=workspace,
            )

            self.assertTrue(registration.restored)
            self.assertEqual(registration.status, "rolled_back")
            self.assertIn("outside active/probationary B_t", registration.reason)
            self.assertFalse(workspace.joinpath("tools/new_tool.py").exists())

    def test_failed_champion_restore_aborts_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            workspace = exp_dir / "workspace"
            workspace.mkdir()
            runtime = AtomicEvolutionRuntime(
                {
                    "evolution_control": {
                        "enabled": True,
                        "stability": {"enabled": True, "auto_rollback": True},
                    }
                },
                exp_dir,
            )
            decision = EvolutionDecision(
                action="rollback",
                reason="paired probation regressed",
                freeze_evolution=True,
                rollback_iteration=1,
                candidate_id="candidate-1",
            )

            with patch(
                "evolution_strategies.runtime.restore_workspace_snapshot",
                return_value=False,
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "failed to restore Champion iteration 1"
                ):
                    runtime.apply_buffer_decision(
                        iteration=3,
                        workspace_dir=workspace,
                        decision=decision,
                    )

    def test_indexes_and_enters_probation_from_paired_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            before = exp_dir / "runs" / "iteration_001" / "input" / "workspace"
            after_input = exp_dir / "runs" / "iteration_002" / "input"
            after = after_input / "workspace"
            before.mkdir(parents=True)
            after.mkdir(parents=True)
            before.joinpath("systemprompt.md").write_text(
                "- Finish when done.\n", encoding="utf-8"
            )
            after.joinpath("systemprompt.md").write_text(
                "- Verify before finishing.\n", encoding="utf-8"
            )
            leaf_id = "system_rules:systemprompt.md#root"
            manifest = {
                "iteration": 1,
                "changes": [
                    {
                        "id": "chg-1",
                        "description": "Require verification",
                        "files": ["systemprompt.md"],
                        "target_leaf_ids": [leaf_id],
                    }
                ],
            }
            manifest_dir = exp_dir / "runs" / "iteration_001" / "evolve"
            manifest_dir.mkdir(parents=True)
            manifest_dir.joinpath("change_manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            config = {
                "evolution_control": {
                    "enabled": True,
                    "stability": {
                        "enabled": True,
                        "probation_windows": 2,
                        "max_leaf_changes": 2,
                        "max_independent_hypotheses": 1,
                    },
                }
            }
            runtime = AtomicEvolutionRuntime(config, exp_dir)
            runtime.controller.bootstrap_champion(1, {"pass_rate": 0.0})
            runtime.controller.register_candidate(
                manifest,
                baseline_iteration=1,
                baseline_pass_rate=0.0,
                baseline_task_results={"task-a": "fail"},
            )

            runtime.index_snapshot(after_input, after)
            self.assertTrue(after_input.joinpath("atomic_leaves.json").exists())

            decision = runtime.observe(
                2,
                {"pass_rate": 1.0, "task_results": {"task-a": "pass"}},
                {"flipped": ["task-a"], "regressed": []},
            )
            self.assertEqual(decision.action, "probation")
            self.assertTrue(decision.freeze_evolution)

    def test_controller_generates_manifest_from_actual_workspace_diff(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            snapshot = exp_dir / "runs" / "iteration_001" / "input" / "workspace"
            workspace = exp_dir / "workspace"
            snapshot.mkdir(parents=True)
            workspace.mkdir(parents=True)
            snapshot.joinpath("systemprompt.md").write_text(
                "- Finish when done.\n", encoding="utf-8"
            )
            workspace.joinpath("systemprompt.md").write_text(
                "- Verify before finishing.\n", encoding="utf-8"
            )
            config = {
                "evolution_control": {
                    "enabled": True,
                    "stability": {
                        "enabled": True,
                        "require_leaf_targets": True,
                        "auto_rollback": True,
                    },
                }
            }
            runtime = AtomicEvolutionRuntime(config, exp_dir)
            runtime.controller.bootstrap_champion(1, {"pass_rate": 0.5})
            exp_dir.joinpath("change_manifest.json").write_text(
                json.dumps(
                    {
                        "iteration": 1,
                        "changes": [{"target_leaf_ids": ["invented-leaf"]}],
                    }
                ),
                encoding="utf-8",
            )

            registration = runtime.register_produced_candidate(
                iteration=1,
                stats={"pass_rate": 0.5, "task_results": {"task-a": "fail"}},
                snapshot_dir=snapshot,
                workspace_dir=workspace,
            )

            self.assertFalse(registration.restored)
            self.assertEqual(registration.status, "challenger")
            generated = json.loads(
                exp_dir.joinpath("change_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                generated["generated_by"], "atomic-evolution-controller"
            )
            self.assertEqual(
                generated["changes"][0]["target_leaf_ids"],
                ["system_rules:systemprompt.md#root"],
            )
            self.assertTrue(
                exp_dir.joinpath(
                    "runs/iteration_001/evolve/change_manifest.json"
                ).exists()
            )
            self.assertEqual(
                workspace.joinpath("systemprompt.md").read_text(encoding="utf-8"),
                "- Verify before finishing.\n",
            )
            candidate = runtime.controller.state.candidates[registration.candidate_id]
            self.assertEqual(candidate.status.value, "challenger")
            self.assertEqual(
                runtime.controller.state.active_candidate_id,
                registration.candidate_id,
            )

    def test_unindexable_candidate_is_quarantined_before_next_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            snapshot = exp_dir / "runs" / "iteration_001" / "input" / "workspace"
            workspace = exp_dir / "workspace"
            snapshot.mkdir(parents=True)
            workspace.mkdir(parents=True)
            baseline = "tools: []\n"
            duplicate = "tools: []\ntools: []\n"
            snapshot.joinpath("code_agent.yaml").write_text(
                baseline, encoding="utf-8"
            )
            workspace.joinpath("code_agent.yaml").write_text(
                duplicate, encoding="utf-8"
            )
            config = {
                "evolution_control": {
                    "enabled": True,
                    "stability": {"enabled": True, "auto_rollback": True},
                }
            }
            runtime = AtomicEvolutionRuntime(config, exp_dir)
            runtime.controller.bootstrap_champion(1, {"pass_rate": 0.5})

            registration = runtime.register_produced_candidate(
                iteration=1,
                stats={"pass_rate": 0.5, "task_results": {}},
                snapshot_dir=snapshot,
                workspace_dir=workspace,
            )

            self.assertTrue(registration.restored)
            self.assertIn("could not be indexed", registration.reason)
            self.assertEqual(
                workspace.joinpath("code_agent.yaml").read_text(encoding="utf-8"),
                baseline,
            )


if __name__ == "__main__":
    unittest.main()
