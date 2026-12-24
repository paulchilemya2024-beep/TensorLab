"""Commands for dataset, storage and input-pipeline experiments."""
from dataclasses import replace
import json
from .config import BenchmarkConfig
from .dataset import create_dataset, verify_dataset
from .storage import benchmark_storage
from .pipeline import PipelineConfig, run_pipeline, export_pipeline, sweep_pipeline
from .workload import import_torch, resolve_device

def add_data_commands(commands):
    generate = commands.add_parser("dataset", help="Create a deterministic on-disk dataset")
    generate.add_argument("--path", required=True)
    generate.add_argument("--records", type=int, default=8192)
    generate.add_argument("--seed", type=int, default=42)
    check = commands.add_parser("verify-dataset", help="Check dataset SHA256 (warms the OS cache)")
    check.add_argument("--path", required=True)
    storage = commands.add_parser("storage", help="Compare buffered sequential and random record reads")
    storage.add_argument("--dataset", required=True)
    storage.add_argument("--reads", type=int, default=2048)
    storage.add_argument("--repeats", type=int, default=3)
    storage.add_argument("--seed", type=int, default=42)
    storage.add_argument("--output", default="results")
    run = commands.add_parser("pipeline", help="Time data loading, transfer and FP32 computation")
    sweep = commands.add_parser("pipeline-sweep", help="Compare input-pipeline settings")
    for cmd in (run, sweep):
        cmd.add_argument("--dataset", required=True)
        cmd.add_argument("--device", choices=["auto","cpu","cuda"], default="auto")
        cmd.add_argument("--workload", choices=["training","inference"], default="training")
        cmd.add_argument("--batch-size", type=int, default=32)
        cmd.add_argument("--warmup", type=int, default=5)
        cmd.add_argument("--steps", type=int, default=30)
        cmd.add_argument("--seed", type=int, default=42)
        cmd.add_argument("--threads", type=int, default=4)
        cmd.add_argument("--sample-interval", type=float, default=1.0)
        cmd.add_argument("--shuffle", action="store_true")
        cmd.add_argument("--output", default="results")
    run.add_argument("--source", choices=["disk","ram"], default="disk")
    run.add_argument("--workers", type=int, default=0)
    run.add_argument("--prefetch", type=int, default=2)
    run.add_argument("--pin-memory", action="store_true")
    sweep.add_argument("--sources", nargs="+", choices=["disk","ram"], default=["disk","ram"])
    sweep.add_argument("--workers", nargs="+", type=int, default=[0,2])
    sweep.add_argument("--prefetches", nargs="+", type=int, default=[2])
    sweep.add_argument("--pin", nargs="+", choices=["off","on"], default=["off"])
    sweep.add_argument("--repeats", type=int, default=2)

def dispatch_data(args):
    if args.command == "dataset":
        print(json.dumps(create_dataset(args.path,args.records,args.seed), indent=2))
        return 0
    if args.command == "verify-dataset":
        print(json.dumps(verify_dataset(args.path), indent=2))
        return 0
    if args.command == "storage":
        folder, result = benchmark_storage(args.dataset,args.reads,args.repeats,args.seed,args.output)
        print(json.dumps(result["aggregates"], indent=2))
        print(f"Results: {folder}")
        return 0
    keys = ("device","workload","batch_size","warmup","steps","seed","threads","sample_interval","shuffle")
    config = PipelineConfig(**{k: getattr(args,k) for k in keys})
    device = resolve_device(BenchmarkConfig(device=config.device), import_torch())
    config = replace(config, device=device)
    if args.command == "pipeline":
        config = replace(config, source=args.source, workers=args.workers,
                         prefetch=args.prefetch, pin_memory=args.pin_memory)
        result = run_pipeline(args.dataset, config)
        folder = export_pipeline(result,args.output)
        print(json.dumps({"summary":result["summary"],"startup":result["startup"],"valid":result["valid"]}, indent=2))
        print(f"Results: {folder}")
        return 0 if result["valid"] else 2
    folder, result = sweep_pipeline(args.dataset,config,args.sources,args.workers,args.prefetches,
                                    [x=="on" for x in args.pin],args.repeats,args.output)
    print(json.dumps({"status":result["status"],"aggregates":result["aggregates"]}, indent=2))
    print(f"Results: {folder}")
    return 0 if result["status"]=="complete" else 2

