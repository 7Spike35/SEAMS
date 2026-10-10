"""Release defaults and bounded discovery are exercised through real controllers."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml
import evolve
from evolution_strategies import DynamicBoundaryController, LeafMutability, build_fixed_leaf_schema
from evolution_strategies.free_selection import validate_free_selection_artifact
from evolution_strategies.periodic_evaluation import PeriodicFullEvaluationPolicy, select_smoothed_checkpoint

ROOT = Path(__file__).resolve().parents[1]

def config():
    return evolve.load_config(str(ROOT / 'configs/seams.yaml'))

@pytest.mark.parametrize('qualify', [True, False])
def test_cap_continues_with_uncovered_atoms_frozen_and_replays(tmp_path, monkeypatch, qualify):
    cfg = config()
    schema = build_fixed_leaf_schema(ROOT / 'agents/code_agent_simple')
    universe = {k for k,v in schema.items() if v.mutability == LeafMutability.EVOLVABLE}
    leaf = 'system_rules:systemprompt.md#root'
    monkeypatch.setattr(evolve, 'EXPERIMENTS_DIR', tmp_path)
    def outcome(_worker, *, pre_iteration, evolvable_leaf_ids):
        changed = qualify and pre_iteration == 1
        return {'outcome': 'neutral' if changed else 'no_change',
                'candidate_status': 'rolled_back', 'global_delta': 0,
                'changed_leaf_ids': [leaf] if changed else [],
                'h0_fingerprint': 'immutable-h0', 'token_usage_summary_path': 'synthetic.json'}
    with patch.object(evolve.subprocess, 'Popen', return_value=SimpleNamespace(wait=lambda:0)) as launch, \
         patch.object(evolve, '_free_selection_worker_outcome', side_effect=outcome):
        replay, name = evolve._run_free_initial_boundary_selection(cfg, 'configs/seams.yaml', experiment_name='bounded')
    assert launch.call_count == 25
    artifact_path = tmp_path / name / 'initial_boundary_selection.json'
    artifact = json.loads(artifact_path.read_text())
    validate_free_selection_artifact(artifact)
    expected = {leaf} if qualify else set()
    assert set(artifact['selection']['qualified_leaf_ids']) == expected
    assert set(artifact['coverage']['untouched_leaf_ids']) == universe - expected
    controller = DynamicBoundaryController(replay, tmp_path / 'formal')
    controller.initialize_or_reconcile(schema, iteration=1)
    assert set(controller.state['active_leaf_ids']) == expected
    assert controller.state['probationary_leaf_ids'] == []
    assert controller.state['permanently_locked_leaf_ids'] == []
    assert controller.state['phase'] == 'harness_evolution'
    assert controller.editable_leaf_ids == expected
    assert controller.should_run_boundary_review
    # A completed artifact resumes without launching additional probes.
    with patch.object(evolve.subprocess, 'Popen', side_effect=AssertionError('probe replay')):
        evolve._run_free_initial_boundary_selection(cfg, 'configs/seams.yaml', experiment_name='bounded')
    # Coverage and worker audit remain fail-closed; missing records are not a cap.
    bad = copy.deepcopy(artifact); bad['coverage']['untouched_leaf_ids'] = []
    with pytest.raises(RuntimeError, match='untouched'): validate_free_selection_artifact(bad)
    bad = copy.deepcopy(artifact); bad['selection']['criteria']['pre_iterations'] = 26
    with pytest.raises(RuntimeError, match='incomplete pre-iterations'): validate_free_selection_artifact(bad)
    bad = copy.deepcopy(artifact); bad['workers'][0]['editable_leaf_ids_at_launch'] = []
    with pytest.raises(RuntimeError, match='complete eligible'): validate_free_selection_artifact(bad)
    bad = copy.deepcopy(artifact); bad['selection']['qualified_leaf_ids'] = sorted(universe)
    with pytest.raises(RuntimeError, match='B0/locks'): validate_free_selection_artifact(bad)


def test_failed_probe_does_not_masquerade_as_budget_completion(tmp_path, monkeypatch):
    monkeypatch.setattr(evolve, 'EXPERIMENTS_DIR', tmp_path)
    with patch.object(evolve.subprocess, 'Popen', return_value=SimpleNamespace(wait=lambda:1)):
        with pytest.raises(RuntimeError, match='exited 1'):
            evolve._run_free_initial_boundary_selection(config(), 'configs/seams.yaml', experiment_name='failed')
    assert not (tmp_path/'failed/initial_boundary_selection.json').exists()


def test_profile_roles_retain_separate_turn_limits(tmp_path):
    cfg = config()
    assert cfg['max_iterations'] == 60 and cfg['harbor']['n_concurrent'] == 10
    assert cfg['evaluation']['harbor']['task_schedule']['batch_size'] == 20
    for name, turns in [('evolve_agent.yaml',500),('evolve_boundary_agent.yaml',40)]:
        target = tmp_path/name; target.write_bytes((ROOT/'agents/evolve_agent'/name).read_bytes())
        evolve.apply_agent_yaml_patch(target, cfg['evolve_agent'], label='test')
        effective = yaml.safe_load(target.read_text())
        assert effective['max_iterations'] == turns
        assert effective['llm_config']['max_tokens'] == 8192
    target = tmp_path/'code_agent.yaml'; target.write_bytes((ROOT/'agents/code_agent_simple/code_agent.yaml').read_bytes())
    evolve.apply_code_agent_patch(tmp_path,'code_agent.yaml',cfg['code_agent_patch'])
    actor = yaml.safe_load(target.read_text())
    assert actor['max_iterations'] == 300 and actor['llm_config']['max_tokens'] == 32000


def test_periodic_block_excludes_old_statistics_and_handles_iteration_gaps():
    policy = PeriodicFullEvaluationPolicy.from_config(config())
    state = {'checkpoints': [
        {'iteration':i,'formal_iteration':i,'fingerprint':'same','pass_rate':1,'checkpoint_path':str(i)} for i in range(1,11)] +
        [{'iteration':19,'formal_iteration':19,'fingerprint':'same','pass_rate':.2,'checkpoint_path':'19'},
         {'iteration':20,'formal_iteration':20,'fingerprint':'new','pass_rate':.6,'checkpoint_path':'20'}]}
    selected = select_smoothed_checkpoint(state=state,trigger_iteration=20,policy=policy)
    assert selected['selected_iteration'] == 20
    assert selected['window_iterations'] == [20]
    assert select_smoothed_checkpoint(state={'checkpoints':state['checkpoints'][:10]},trigger_iteration=20,policy=policy) is None
    # Scheduling iterations can include initial discovery; blocks use the formal clock.
    for row in state['checkpoints']: row['iteration'] += 25
    selected = select_smoothed_checkpoint(state=state,trigger_iteration=45,trigger_formal_iteration=20,policy=policy)
    assert selected['selected_iteration'] == 45 and selected['window_iterations'] == [45]
