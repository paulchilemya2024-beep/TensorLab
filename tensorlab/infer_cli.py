import json
from dataclasses import replace
from .inference import InferenceConfig,run_inference,export_inference,sweep_inference
from .workload import import_torch,resolve_device
from .config import BenchmarkConfig

def add_infer_commands(commands):
    run=commands.add_parser("infer",help="Run concurrent in-process inference")
    sweep=commands.add_parser("infer-sweep",help="Sweep clients, workers, batches or offered rates")
    for cmd in (run,sweep):
        cmd.add_argument("--backend",choices=["torch","mock"],default="torch")
        cmd.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
        cmd.add_argument("--precision",choices=["fp32","amp-fp16","amp-bf16"],default="fp32")
        cmd.add_argument("--requests",type=int,default=200)
        cmd.add_argument("--batch-wait-ms",type=float,default=2)
        cmd.add_argument("--queue-capacity",type=int,default=64)
        cmd.add_argument("--admission-timeout-ms",type=float,default=1000)
        cmd.add_argument("--slo-ms",type=float,default=100)
        cmd.add_argument("--warmup",type=int,default=3)
        cmd.add_argument("--threads",type=int,default=2)
        cmd.add_argument("--seed",type=int,default=42)
        cmd.add_argument("--sample-interval",type=float,default=1)
        cmd.add_argument("--mock-base-ms",type=float,default=3)
        cmd.add_argument("--mock-item-ms",type=float,default=1)
        cmd.add_argument("--output",default="results")
    run.add_argument("--clients",type=int,default=None)
    run.add_argument("--workers",type=int,default=1)
    run.add_argument("--max-batch",type=int,default=4)
    run.add_argument("--rate",type=float)
    sweep.add_argument("--clients",nargs="+",type=int,default=[1,4,8])
    sweep.add_argument("--workers",nargs="+",type=int,default=[1])
    sweep.add_argument("--batch-sizes",nargs="+",type=int,default=[1,4])
    sweep.add_argument("--rates",nargs="+",type=float,default=[])
    sweep.add_argument("--repeats",type=int,default=2)

def dispatch_infer(args):
    keys=("backend","device","precision","requests","batch_wait_ms","queue_capacity","admission_timeout_ms",
          "slo_ms","warmup","threads","seed","sample_interval","mock_base_ms","mock_item_ms")
    base=InferenceConfig(**{k:getattr(args,k) for k in keys})
    if base.backend=="torch":
        device=resolve_device(BenchmarkConfig(device=base.device,precision=base.precision),import_torch())
        base=replace(base,device=device)
    if args.command=="infer":
        clients=args.clients if args.clients is not None else (1 if args.rate is not None else 4)
        cfg=replace(base,clients=clients,workers=args.workers,max_batch=args.max_batch,arrival_rate=args.rate)
        result=run_inference(cfg)
        folder=export_inference(result,args.output)
        print(json.dumps({"backend":result["backend"],"summary":result["summary"]},indent=2))
        print(f"Results: {folder}")
        return 0 if not result["summary"]["failed"] else 2
    folder,result=sweep_inference(base,args.clients,args.workers,args.batch_sizes,args.rates,args.repeats,args.output)
    print(json.dumps({"backend":result["backend"],"status":result["status"],"aggregates":result["aggregates"]},indent=2))
    print(f"Results: {folder}")
    return 0 if result["status"]=="complete" else 2

