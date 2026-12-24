"""Job pod entrypoint. Only allowlisted TensorLab CLI workloads may run."""
import argparse
import json
from pathlib import Path
import subprocess
from .jobspec import build_commands
from .kube import job_name,kube_params

def run_worker(kind,params,id,state="/state"):
    job_name(id)
    root=Path(state).resolve()/"jobs"/id
    root.mkdir(parents=True,exist_ok=True)
    # A second pod cannot overwrite artifacts for the same job.
    with (root/"job.log").open("x",encoding="utf-8") as log:
        for command in build_commands(kind,kube_params(kind,params),root):
            log.write("Running "+command[4]+"\n")
            log.flush()
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,shell=False)
            if result.returncode!=0:
                print("Benchmark failed; see persistent job.log")
                return result.returncode
    marker=root/"worker-complete.json"
    with marker.open("x",encoding="utf-8") as file:
        json.dump({"job_id":id,"exit_code":0},file)
    print("Benchmark completed; reports saved on shared volume")
    return 0

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--kind",required=True)
    parser.add_argument("--params-json",required=True)
    parser.add_argument("--job-id",required=True)
    args=parser.parse_args()
    return run_worker(args.kind,json.loads(args.params_json),args.job_id)

if __name__=="__main__":
    raise SystemExit(main())

