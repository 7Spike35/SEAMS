"""Selection protocol v5 and explicit user-supplied formal boundaries."""
import copy
from pathlib import Path
import tempfile
import unittest

import evolve
from evolution_strategies import DynamicBoundaryController, build_fixed_leaf_schema
from evolution_strategies.free_selection import (
    free_selection_progress, soft_frontier_leaf_ids,
    summarize_free_selection, validate_free_selection_artifact,
)


class SelectedNonnegativeTests(unittest.TestCase):
    def artifact(self, categories):
        universe = sorted({leaf for leaf, _ in categories})
        records, workers = [], []
        for i, (leaf, category) in enumerate(categories, 1):
            progress = free_selection_progress(records, max_modifications_per_leaf=2)
            blocked = progress['blocked_leaf_ids']
            workers.append({
                'pre_iteration': i, 'blocked_leaf_ids_at_launch': blocked,
                'editable_leaf_ids_at_launch': sorted(set(universe)-set(blocked)),
                'soft_frontier_leaf_ids_at_launch': soft_frontier_leaf_ids(
                    universe, visited_leaf_ids=progress['visited_leaf_ids'],
                    blocked_leaf_ids=blocked, seed='0', frontier_size=3),
            })
            records.append({'pre_iteration': i, 'outcome': {
                'candidate_status': 'champion' if category == 'positive' else 'rolled_back',
                'outcome': category, 'changed_leaf_ids': [leaf],
                'global_delta': {'positive': .25, 'neutral': 0, 'negative': -.25, 'hard_error': -.25}[category],
                'h0_fingerprint': 'immutable-h0',
            }})
        qualified, locked, outcomes = summarize_free_selection(records)
        progress = free_selection_progress(records, max_modifications_per_leaf=2)
        return {
            'schema_version': 5,
            'selection': {
                'qualified_leaf_ids': qualified, 'permanently_locked_leaf_ids': locked,
                'pre_iteration_outcomes': outcomes,
                'criteria': {'selection_strategy': 'free_diff_attribution',
                    'attribution_method': 'post_hoc_atomic_diff', 'paired_global_delta': '>= 0',
                    'probe_harness_retained': False, 'pre_iterations': len(records),
                    'max_modifications_per_leaf': 2, 'validated_outcomes_visit_cap': True,
                    'execution_mode': 'serial', 'worker_concurrency': 1,
                    'frontier_is_write_boundary': False},
            },
            'coverage': {'pre_iterations_completed': len(records), 'untouched_leaf_ids': [],
                'leaf_universe_ids': universe, 'leaf_universe_count': len(universe),
                'selection_visit_counts': progress['visit_counts'],
                'touched_leaf_ids': progress['visited_leaf_ids'],
                'visit_capped_leaf_ids': progress['visit_capped_leaf_ids']},
            'workers': workers,
        }

    def test_tie_alone_can_form_b0_without_retaining_probe(self):
        artifact = self.artifact([('a', 'neutral')])
        validate_free_selection_artifact(artifact)
        self.assertEqual(artifact['selection']['qualified_leaf_ids'], ['a'])
        self.assertFalse(artifact['selection']['criteria']['probe_harness_retained'])

    def test_two_attempt_retirement_and_hard_error_override(self):
        artifact = self.artifact([('a', 'neutral'), ('a', 'negative'),
                                  ('b', 'neutral'), ('b', 'hard_error'), ('c', 'positive')])
        validate_free_selection_artifact(artifact)
        self.assertEqual(artifact['selection']['qualified_leaf_ids'], ['a', 'c'])
        self.assertEqual(artifact['selection']['permanently_locked_leaf_ids'], ['b'])
        self.assertEqual(artifact['workers'][2]['blocked_leaf_ids_at_launch'], ['a'])
        self.assertEqual(artifact['workers'][4]['blocked_leaf_ids_at_launch'], ['a', 'b'])

    def test_neutral_cannot_hide_negative_nonfinite_or_hard_error(self):
        original = self.artifact([('a', 'neutral')])
        for key, value in [('global_delta', -.25), ('global_delta', float('nan')),
                           ('global_delta', float('inf')), ('global_delta', None),
                           ('candidate_status', 'rejected'), ('candidate_crashed', True),
                           ('harness_load_failure', True), ('invalid_modification', True)]:
            with self.subTest(key=key, value=value):
                artifact = copy.deepcopy(original)
                artifact['selection']['pre_iteration_outcomes']['pre_iteration_001'][key] = value
                with self.assertRaisesRegex(RuntimeError, 'invalid neutral'):
                    validate_free_selection_artifact(artifact)

    def test_v5_rejects_legacy_cap_and_launch_that_reexposes_capped_leaf(self):
        original = self.artifact([('a', 'neutral'), ('a', 'negative'), ('b', 'positive')])
        artifact = copy.deepcopy(original)
        artifact['selection']['criteria']['max_modifications_per_leaf'] = 3
        with self.assertRaisesRegex(RuntimeError, 'max_modifications_per_leaf'):
            validate_free_selection_artifact(artifact)
        original['workers'][2]['blocked_leaf_ids_at_launch'] = []
        with self.assertRaisesRegex(RuntimeError, 'prior-completion eligibility'):
            validate_free_selection_artifact(original)

    def test_v4_neutral_remains_excluded_on_replay(self):
        artifact = self.artifact([('a', 'neutral'), ('b', 'positive')])
        artifact['schema_version'] = 4
        artifact['selection']['criteria'].update(paired_global_delta='> 0', max_modifications_per_leaf=3)
        artifact['selection']['qualified_leaf_ids'] = ['b']
        validate_free_selection_artifact(artifact)
        artifact['selection']['qualified_leaf_ids'].append('a')
        with self.assertRaisesRegex(RuntimeError, 'B0/locks'):
            validate_free_selection_artifact(artifact)


class ManualBoundaryTests(unittest.TestCase):
    def test_exact_deduplicated_six_leaf_boundary_and_no_selection(self):
        source = Path(__file__).resolve().parents[1] / 'agents/code_agent_simple'
        leaves = build_fixed_leaf_schema(source)
        requested = [
            'tool_descriptions:tool_descriptions/run_shell_command.tool.yaml#$.description',
            'tool_implementations:tools/shell_tools/run_shell_command.py#module_contract',
            'system_rules:systemprompt.md#root',
            'short_term_memory:ShortTermMEMORY.md#agent-added-memories',
            'short_term_memory:ShortTermMEMORY.md#short-term-memory',
            'long_term_memory:LongTermMEMORY.md#agent-added-memories',
        ]
        config = {'evolution_control': {'enabled': True, 'dynamic_boundary': {
            'enabled': True, 'initial_boundary': {'mode': 'manual'},
            'seed': {'leaf_ids': requested + requested[:1]},
        }}}
        with tempfile.TemporaryDirectory() as tmp:
            controller = DynamicBoundaryController(config, Path(tmp))
            controller.initialize_or_reconcile(leaves, iteration=1)
            self.assertEqual(controller.state['active_leaf_ids'], sorted(requested))
            self.assertEqual(controller.state['probationary_leaf_ids'], [])
            self.assertEqual(controller.state['phase'], 'harness_evolution')
            self.assertEqual(controller.state['seed_initialization']['mode'], 'manual_explicit')
            self.assertFalse(evolve._initial_boundary_selection_enabled(config))
            for invalid in [[], ['unknown-leaf'], ['system_rules:code_agent.yaml#$.system_prompt']]:
                bad = copy.deepcopy(config)
                bad['evolution_control']['dynamic_boundary']['seed']['leaf_ids'] = invalid
                with self.assertRaisesRegex(ValueError, 'explicit evolvable'):
                    DynamicBoundaryController(bad, Path(tmp)/'bad').initialize_or_reconcile(leaves, iteration=1)
            for field, value in [('fraction', .5), ('patterns', ['*'])]:
                bad = copy.deepcopy(config)
                bad['evolution_control']['dynamic_boundary']['seed'][field] = value
                with self.assertRaisesRegex(ValueError, 'fractions or patterns'):
                    DynamicBoundaryController(bad, Path(tmp)/'bad').initialize_or_reconcile(leaves, iteration=1)
