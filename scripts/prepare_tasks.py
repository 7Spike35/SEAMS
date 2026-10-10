"""Build single-container task images into a separate, immutable task copy."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import tomllib

import toml
import yaml

ROOT = Path(__file__).resolve().parents[1]

def digest_tree(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file()}

def prepare(source, output, runtime, *, run=subprocess.run):
    source, output = source.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(source):
        raise ValueError('Output must be a new directory outside the source dataset')
    manifest = yaml.safe_load((ROOT/'configs/terminal_bench/task-manifest-v2-1-cyclic-89.yaml').read_text())
    tasks = [row['id'] for row in manifest['partitions']['stream']]
    plans = []
    for task in tasks:
        folder = source/task
        for required in ['task.toml','instruction.md','tests']:
            if not (folder/required).exists(): raise ValueError(f'Missing {task}/{required}')
        cfg = tomllib.loads((folder/'task.toml').read_text())
        env = folder/'environment'
        if (env/'docker-compose.yaml').exists() or (env/'docker-compose.yml').exists():
            raise ValueError(f'{task}: multi-container task needs separate image preparation')
        image = cfg.get('environment',{}).get('docker_image')
        if not image and not (env/'Dockerfile').exists():
            raise ValueError(f'{task}: no Dockerfile or prebuilt image')
        plans.append((task,cfg,image))
    output.parent.mkdir(parents=True,exist_ok=True)
    before = digest_tree(source)
    with tempfile.TemporaryDirectory(prefix='.seams-prepare-',dir=output.parent) as tmp:
        prepared = Path(tmp)/'tasks'; prepared.mkdir()
        records = []
        for task,cfg,image in plans:
            safe = re.sub(r'[^a-z0-9_.-]', '-', task.lower())
            base = image or f'seams-base/{safe}:local'
            if image:
                run(['docker','image','inspect',image],check=True,stdout=subprocess.DEVNULL)
            else:
                run(['docker','build','-t',base,str(source/task/'environment')],check=True)
            final = f'seams-task/{safe}:local'
            run(['docker','build','-f',str(ROOT/'deploy/opensandbox/nexau-layer.Dockerfile'),
                 '--build-arg',f'TASK_IMAGE={base}','--build-arg',f'RUNTIME_SEED_IMAGE={runtime}',
                 '-t',final,str(ROOT/'deploy/opensandbox')],check=True)
            run(['docker','run','--rm','--entrypoint','/opt/nexau-venv/bin/nexau-harbor',final,'--help'],check=True)
            shutil.copytree(source/task,prepared/task)
            cfg.setdefault('environment',{})['docker_image'] = final
            (prepared/task/'task.toml').write_text(toml.dumps(cfg))
            records.append({'task':task,'image':final,'original_files':digest_tree(source/task)})
        if digest_tree(source) != before: raise RuntimeError('Source dataset changed during preparation')
        (prepared/'image-manifest.json').write_text(json.dumps(records,indent=2)+'\n')
        prepared.rename(output)
    return records

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--runtime-image',default='seams-runtime:local')
    a=p.parse_args(); print(f'Prepared {len(prepare(a.source,a.output,a.runtime_image))} tasks.')

if __name__ == '__main__': main()
