"""Small real NexAU/seed-tool smoke test against an existing local model API.

Runs only in a fresh temporary workspace. This is not a benchmark score or a
complete evolution experiment. Use a trusted/self-hosted endpoint. An external
timeout should bound the process; --max-output caps each model response.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import evolve

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default=os.environ.get('LLM_BASE_URL'))
    parser.add_argument('--model', default=os.environ.get('LLM_MODEL'))
    parser.add_argument('--max-output', type=int, default=2048)
    parser.add_argument('--disable-thinking', action='store_true', help='Only for endpoints supporting enable_thinking')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.base_url or not args.model:
        parser.error('--base-url and --model (or LLM environment variables) are required')
    if args.output.exists():
        parser.error('Refusing to overwrite an existing report')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started=time.monotonic()
    with tempfile.TemporaryDirectory(prefix='seams-smoke-') as tmp:
        root=Path(tmp); harness=root/'harness'; work=root/'work'; work.mkdir()
        shutil.copytree(ROOT/'agents/code_agent_simple',harness,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        cfg=yaml.safe_load((harness/'code_agent.yaml').read_text())
        cfg.update(max_iterations=8, max_context_tokens=16000, sandbox_config={'type':'local','work_dir':str(work)})
        cfg['llm_config']={'model':args.model,'base_url':args.base_url,'api_key':os.environ.get('LLM_API_KEY','EMPTY'),
            'api_type':'openai_chat_completion','stream':False,'max_tokens':args.max_output,'temperature':0.0,'timeout':90}
        if args.disable_thinking:
            cfg['llm_config']['extra_body']={'chat_template_kwargs':{'enable_thinking':False}}
        (harness/'code_agent.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
        sys.path.insert(0,str(harness))
        evolve.install_nexau_openai_tool_call_compat()
        from nexau import Agent
        agent=Agent.from_yaml(config_path=harness/'code_agent.yaml')
        result=agent.run(message='Use run_shell_command to create answer.json in the working directory containing the JSON object {"sum": 42}. Read it back using Python and assert the value is 42. Do not access other directories or use background processes. Then finish.',
            context={'date':'2026-01-01','username':'smoke-test','working_directory':str(work)})
        answer=json.loads((work/'answer.json').read_text())
        assert answer == {'sum':42}, answer
        raw=[]
        for tracer in agent.config.tracers:
            if hasattr(tracer,'dump_traces'): raw=tracer.dump_traces()
        text=json.dumps(raw,default=str)
        assert 'run_shell_command' in text, 'Missing tool execution trace'
        report={'passed':True,'scope':'Real seed harness load, model inference, shell tool, artifact verification',
            'benchmark_score':False,'model':args.model,'seconds':round(time.monotonic()-started,3),
            'answer':answer,'has_tool_trace':True,'result_type':type(result).__name__}
        args.output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2))

if __name__ == '__main__': main()
