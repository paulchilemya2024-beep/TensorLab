import argparse
import json
import sys
from dataclasses import replace
from .config import BenchmarkConfig, PRECISIONS
from .hardware import inspect_hardware
from .report import export_result
from .workload import run_benchmark, import_torch, resolve_device
from .compare import compare
from .data_cli import add_data_commands, dispatch_data
from .infer_cli import add_infer_commands, dispatch_infer

def main(argv=None):
    parser = argparse.ArgumentParser(prog="tensorlab")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("inspect", help="Detect hardware and PyTorch")
    run = commands.add_parser("run", help="Run a benchmark")
    sweep = commands.add_parser("compare", help="Compare FP32 and AMP in repeated paired runs")
    for command in (run, sweep):
        command.add_argument("--workload", choices=["training", "inference"], default="inference")
        command.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        command.add_argument("--warmup", type=int, default=5)
        command.add_argument("--steps", type=int, default=30)
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--threads", type=int, default=4)
        command.add_argument("--sample-interval", type=float, default=1.0)
        command.add_argument("--output", default="results")
    run.add_argument("--batch-size", type=int, default=32)
    run.add_argument("--precision", choices=PRECISIONS, default="fp32")
    sweep.add_argument("--batch-sizes", type=int, nargs="+", default=[16, 32, 64])
    sweep.add_argument("--repeats", type=int, default=3)
    sweep.add_argument("--amp-precision", choices=PRECISIONS[1:], default="amp-fp16")
    add_data_commands(commands)
    add_infer_commands(commands)
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            print(json.dumps(inspect_hardware(), indent=2))
        elif args.command == "run":
            config = BenchmarkConfig(**{k: v for k, v in vars(args).items()
                                        if k not in ("command", "output")})
            result = run_benchmark(config)
            folder = export_result(result, args.output)
            print(json.dumps({"summary": result["summary"], "validation": result["validation"]}, indent=2))
            print(f"Results: {folder}")
            return 0 if result["validation"]["valid_for_comparison"] else 2
        elif args.command == "compare":
            config = BenchmarkConfig(**{k: v for k, v in vars(args).items()
                          if k not in ("command", "output", "batch_sizes", "repeats", "amp_precision")})
            device = resolve_device(replace(config, precision=args.amp_precision), import_torch())
            config = replace(config, device=device)
            folder, result = compare(config, args.batch_sizes, args.repeats, args.amp_precision, args.output)
            print(json.dumps({"status": result["status"], "aggregates": result["aggregates"]}, indent=2))
            print(f"Results: {folder}")
            return 0 if result["status"] == "complete" else 2
        elif args.command in ("infer", "infer-sweep"):
            return dispatch_infer(args)
        else:
            return dispatch_data(args)
        return 0
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"TensorLab: {exc}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    sys.exit(main())




