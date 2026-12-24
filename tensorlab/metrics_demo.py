"""Print real exposition samples without FastAPI or Docker."""
import argparse
import time
from .jobs import JobManager
from .prometheus import MetricsCollector

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--state",default="state-demo")
    args=parser.parse_args()
    manager=JobManager(args.state)
    collector=MetricsCollector(manager)
    collector.collect_once()
    time.sleep(.3)
    print(collector.collect_once(),end="")

if __name__=="__main__":
    main()

