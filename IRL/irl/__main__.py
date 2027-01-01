import argparse
from pathlib import Path
import json, sys
from . import IRLError, Runtime, parse
from .runtime import validate
from .demo import DemoBackend, DemoReasoner

def main(argv=None):
    p=argparse.ArgumentParser(prog="irl",description="IRL 0.1 offline prototype")
    sub=p.add_subparsers(dest="command",required=True)
    check=sub.add_parser("check",help="parse and validate an IRL program")
    check.add_argument("file",type=Path)
    run=sub.add_parser("run",help="execute using fictional offline adapters")
    run.add_argument("file",type=Path)
    run.add_argument("--output","-o",type=Path,help="save full JSON report")
    run.add_argument("--max-iterations",type=int,default=5)
    run.add_argument("--max-collections",type=int,default=30)
    run.add_argument("--approve-ai-assisted",action="store_true",
                     help="approve simulated AI-assisted calls for this demo only")
    run.add_argument("--ollama-model",help="optional model already installed in an authorized Ollama instance")
    run.add_argument("--ollama-url",default="http://localhost:11434")
    a=p.parse_args(argv)
    try:
        src=a.file.read_text(encoding="utf-8")
        if a.command=="check":
            program=parse(src)
            for node in program.body: validate(node)
            print(f"OK: {program.words[1]}")
            return 0
        reasoner=DemoReasoner()
        if a.ollama_model:
            from .ollama import OllamaReasoner
            reasoner=OllamaReasoner(a.ollama_model,a.ollama_url)
        runtime=Runtime(DemoBackend(),reasoner,max_iterations=a.max_iterations,
                        max_collections=a.max_collections,
                        approve=lambda collector,args,scope:a.approve_ai_assisted)
        report=runtime.run(src)
        report["backend_mode"]="fictional_demo"
        report["reasoner_mode"]="ollama" if a.ollama_model else "fictional_rules"
        if a.output:
            a.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
        print(json.dumps(report,indent=2,ensure_ascii=False))
        return 0
    except (OSError,IRLError,ValueError,KeyError) as e:
        print(f"IRL error: {e}",file=sys.stderr)
        return 1

if __name__=="__main__": raise SystemExit(main())
