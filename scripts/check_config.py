"""Validate a configuration and its fixed atomic schema without model calls."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evolve
from evolution_strategies import build_fixed_leaf_schema, AtomicEvolutionRuntime
from evolution_strategies.stability import StabilityPolicy
from tempfile import TemporaryDirectory

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/seams.yaml')
    parser.add_argument('--check-dataset', action='store_true')
    args = parser.parse_args()
    cfg = evolve.load_config(args.config)
    evolve.validate_mode_config(cfg)
    StabilityPolicy.from_config(cfg)
    actor = evolve.get_llm_config(cfg, 'agent')
    editor = evolve.get_llm_config(cfg, 'evolve')
    if cfg.get('experiment', {}).get('require_same_model'):
        assert actor['model'] == editor['model'], 'Actor and Evolve must use the same model'
    leaves = build_fixed_leaf_schema(evolve.resolve_source_dir(cfg))
    assert leaves, 'No atomic leaves found'
    if args.check_dataset:
        dataset = Path(cfg['path']).expanduser()
        assert dataset.is_dir(), 'Dataset directory does not exist'
        assert any(dataset.glob('*/task.toml')), 'No Harbor tasks found'
    with TemporaryDirectory(prefix='seams-config-') as tmp:
        AtomicEvolutionRuntime(cfg, Path(tmp))
        cmd = evolve._build_harbor_cmd(cfg, Path(tmp)/'workspace', cfg['agent_config_filename'], Path(tmp)/'runs')
        assert '--config' in cmd
    print(json.dumps({'valid': True, 'model': actor['model'], 'indexed_atoms': len(leaves),
        'initial_boundary': cfg['evolution_control']['dynamic_boundary']['initial_boundary']['mode'],
        'retention': cfg['evolution_control']['stability']['acceptance_mode'],
        'full_checkpoint_selection': cfg['evolution_control']['periodic_full_evaluation']['checkpoint_selection']}, indent=2))

if __name__ == '__main__': main()
