"""Demonstrate the durable job worker without FastAPI or PyTorch."""
import argparse
import json
import time
from .jobs import JobManager,TERMINAL

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--state",default="state-demo")
    args=parser.parse_args()
    manager=JobManager(args.state,timeout_s=60)
    manager.start()
    try:
        jobs=[manager.submit("storage",{"records":512,"reads":512,"repeats":3}),
              manager.submit("inference",{"backend":"mock","requests":120,"clients":4,"max_batch":4,"warmup":1})]
        deadline=time.monotonic()+60
        while time.monotonic()<deadline:
            jobs=[manager.store.get(job["id"]) for job in jobs]
            if all(job["status"] in TERMINAL for job in jobs):
                break
            time.sleep(.1)
        print(json.dumps([{"job":job,"artifacts":manager.artifacts(job["id"])} for job in jobs],indent=2))
        return 0 if all(job["status"]=="succeeded" for job in jobs) else 1
    finally:
        manager.stop()

if __name__=="__main__":
    raise SystemExit(main())

