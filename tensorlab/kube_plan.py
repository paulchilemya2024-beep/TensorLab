"""Generate a Job manifest without contacting a cluster."""
import argparse
import json
import uuid
from .kube import KubeSettings,build_job

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--kind",required=True)
    p.add_argument("--params-json",default="{}")
    p.add_argument("--job-id",default=None)
    p.add_argument("--timeout",type=int,default=900)
    args=p.parse_args()
    print(json.dumps(build_job(args.kind,json.loads(args.params_json),args.job_id or uuid.uuid4().hex,
                               KubeSettings.from_env(),args.timeout),indent=2))
if __name__=="__main__":
    main()

