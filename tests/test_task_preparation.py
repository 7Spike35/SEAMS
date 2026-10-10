"""Preparation preserves benchmark content and publishes only after all builds pass."""
from pathlib import Path
import subprocess
import tomllib
import pytest
import yaml
from scripts.prepare_tasks import ROOT, prepare, digest_tree


def dataset(tmp_path):
    source = tmp_path/'original'; source.mkdir()
    manifest = yaml.safe_load((ROOT/'configs/terminal_bench/task-manifest-v2-1-cyclic-89.yaml').read_text())
    for row in manifest['partitions']['stream']:
        task=source/row['id']; (task/'tests').mkdir(parents=True)
        (task/'instruction.md').write_text('Unmodified instruction')
        (task/'tests/test.sh').write_text('exit 0\n')
        (task/'task.toml').write_text('[environment]\ndocker_image="example:original"\ncpus=2\nmemory_mb=2048\n[agent]\ntimeout_sec=900\n[verifier]\ntimeout_sec=450\n')
    return source


def test_preparation_preserves_content_and_resources(tmp_path):
    source=dataset(tmp_path); before=digest_tree(source); output=tmp_path/'prepared'; calls=[]
    records=prepare(source,output,'runtime:test',run=lambda cmd,**kwargs:calls.append(cmd))
    assert len(records)==89 and digest_tree(source)==before
    for row in records:
        task=row['task']
        original=tomllib.loads((source/task/'task.toml').read_text())
        prepared=tomllib.loads((output/task/'task.toml').read_text())
        prepared['environment']['docker_image']=original['environment']['docker_image']
        assert prepared==original
        for name in ['instruction.md','tests/test.sh']:
            assert (output/task/name).read_bytes()==(source/task/name).read_bytes()
    assert len([c for c in calls if c[:2]==['docker','run']])==89
    with pytest.raises(ValueError): prepare(source,output,'runtime:test')
    with pytest.raises(ValueError): prepare(source,source/'overwrite','runtime:test')


def test_failed_build_never_publishes_partial_dataset(tmp_path):
    source=dataset(tmp_path); before=digest_tree(source); output=tmp_path/'failed'
    def fail(cmd,**kwargs): raise subprocess.CalledProcessError(1,cmd)
    with pytest.raises(subprocess.CalledProcessError): prepare(source,output,'runtime:test',run=fail)
    assert not output.exists() and digest_tree(source)==before
