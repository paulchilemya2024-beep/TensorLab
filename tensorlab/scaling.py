"""Open-loop load grid with independent confirmation of tested SLO capacity."""
import argparse
import csv
from dataclasses import asdict,replace
from datetime import datetime,timezone
import json
import math
from pathlib import Path
from statistics import median
from .inference import InferenceConfig,run_inference,export_inference

def finite(value):
    return type(value) in (int,float) and math.isfinite(value)

def evaluate(summary,min_slo,max_reject,slo_ms):
    checks={
      "no_service_failures":summary.get("failed")==0,
      "rejection_limit":finite(summary.get("rejection_pct")) and summary["rejection_pct"]<=max_reject,
      "slo_success":finite(summary.get("slo_success_pct_all_attempts")) and summary["slo_success_pct_all_attempts"]>=min_slo,
      "successful_scheduled_p95":finite(summary.get("p95_scheduled_latency_ms")) and summary["p95_scheduled_latency_ms"]<=slo_ms}
    return {"passed":all(checks.values()),"checks":checks}

def resources(result):
    rows=result["resource_samples"]
    cpu=[s["host_cpu_pct"] for s in rows if finite(s.get("host_cpu_pct"))]
    ram=[s["host_ram_pct"] for s in rows if finite(s.get("host_ram_pct"))]
    return {"resource_samples":len(rows),"mean_host_cpu_pct":sum(cpu)/len(cpu) if cpu else None,
            "peak_host_ram_pct":max(ram) if ram else None}

def _csv(path,rows):
    if not rows:return
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def scale(base,rates,worker_counts,duration,holdout_duration,repeats,holdout_repeats,
          min_slo,max_reject,output,runner=run_inference):
    if (not rates or not worker_counts or len(set(rates))!=len(rates)
        or len(set(worker_counts))!=len(worker_counts) or len(rates)>20 or len(worker_counts)>8):
        raise ValueError("Use distinct nonempty rates and workers (maximum 20 and 8)")
    rates=sorted(rates);worker_counts=sorted(worker_counts)
    if any(not finite(r) or r<=0 for r in rates) or any(type(w) is not int or not 1<=w<=8 for w in worker_counts):
        raise ValueError("Rates must be positive and workers 1-8")
    if (not finite(duration) or not finite(holdout_duration) or not .1<=duration<=holdout_duration<=120
        or not 1<=repeats<=10 or not 1<=holdout_repeats<=10 or not 0<min_slo<=100 or not 0<=max_reject<=100):
        raise ValueError("Invalid duration, repeats or SLO bounds")
    if not all(1<=math.ceil(r*d)<=10000 for r in rates for d in (duration,holdout_duration)):
        raise ValueError("Each trial must contain 1-10000 attempted requests")
    if base.device=="auto": raise ValueError("Select cpu or cuda explicitly")
    configs=[(w,r) for w in worker_counts for r in rates]
    for w,r in configs:
        replace(base,workers=w,clients=1,arrival_rate=r,requests=math.ceil(r*duration))
    folder=Path(output);folder.mkdir(parents=True,exist_ok=False)
    trials=[]
    metrics=("completed_rps","p95_scheduled_latency_ms","p95_queue_ms","rejection_pct","failure_pct",
             "slo_success_pct_all_attempts","mean_batch_size","process_cpu_seconds",
             "process_cpu_seconds_per_request","worker_service_occupancy_pct","cuda_peak_allocated_bytes",
             "mean_host_cpu_pct","peak_host_ram_pct","resource_samples")

    def run(w,r,d,phase,i):
        row={"phase":phase,"workers":w,"target_rps":r,"trial":i+1,"duration_s":d,
             "attempted_requests":math.ceil(r*d),"passed":False,"status":"error","path":None,
             "error":None,"checks":{},"metrics":{}}
        try:
            cfg=replace(base,clients=1,workers=w,arrival_rate=r,requests=row["attempted_requests"])
            result=runner(cfg)
            path=export_inference(result,folder/"runs")
            row["path"]=path.relative_to(folder).as_posix()
            summary=result["summary"]
            gate=evaluate(summary,min_slo,max_reject,base.slo_ms)
            row.update(passed=gate["passed"],checks=gate["checks"],status="evaluated",
                       metrics={**{k:summary.get(k) for k in metrics},**resources(result)})
        except (RuntimeError,ValueError,OSError) as exc:
            row["error"]=str(exc)[:500]
        trials.append(row)

    for i in range(repeats):
        for w,r in configs if i%2==0 else list(reversed(configs)):
            run(w,r,duration,"explore",i)
    aggregates=[]
    for w,r in configs:
        subset=[t for t in trials if t["phase"]=="explore" and t["workers"]==w and t["target_rps"]==r]
        row={"workers":w,"target_rps":r,"passing_trials":sum(t["passed"] for t in subset),
             "requested_trials":repeats,"evaluated_trials":sum(t["status"]=="evaluated" for t in subset)}
        for key in metrics:
            values=[t["metrics"].get(key) for t in subset if finite(t["metrics"].get(key))]
            row[key]=median(values) if values else None
        aggregates.append(row)
    selected=[]
    for w in worker_counts:
        valid=[r["target_rps"] for r in aggregates if r["workers"]==w and r["passing_trials"]==repeats]
        if valid: selected.append((w,max(valid)))
    for i in range(holdout_repeats):
        for w,r in selected if i%2==0 else list(reversed(selected)):
            run(w,r,holdout_duration,"holdout",i)
    capacities=[]
    for w in worker_counts:
        target=next((r for worker,r in selected if worker==w),None)
        validation=[t for t in trials if t["phase"]=="holdout" and t["workers"]==w]
        confirmed=target if target is not None and len(validation)==holdout_repeats and all(t["passed"] for t in validation) else None
        capacities.append({"workers":w,"exploratory_rate_rps":target,"confirmed_tested_rate_rps":confirmed,
                           "holdout_passes":sum(t["passed"] for t in validation),
                           "holdout_trials":len(validation),"grid_ceiling_hit":confirmed==rates[-1],
                           "grid_rate_ratio":None,"worker_normalized_grid_ratio":None})
    reference=capacities[0]
    for row in capacities:
        if reference["confirmed_tested_rate_rps"] and row["confirmed_tested_rate_rps"]:
            ratio=row["confirmed_tested_rate_rps"]/reference["confirmed_tested_rate_rps"]
            row["grid_rate_ratio"]=ratio
            row["worker_normalized_grid_ratio"]=ratio/(row["workers"]/reference["workers"])
    status="complete" if all(t["status"]=="evaluated" for t in trials) else "partial"
    result={"schema_version":1,"status":status,"timestamp_utc":datetime.now(timezone.utc).isoformat(),
            "backend":base.backend,"base_config":asdict(base),"rates":rates,"worker_counts":worker_counts,
            "duration_s":duration,"holdout_duration_s":holdout_duration,"repeats":repeats,
            "holdout_repeats":holdout_repeats,"min_slo_pct":min_slo,"max_reject_pct":max_reject,
            "aggregates":aggregates,"capacities":capacities,"trials":trials}
    (folder/"scale.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    _csv(folder/"grid.csv",aggregates);_csv(folder/"capacity.csv",capacities)
    (folder/"report.md").write_text(report_markdown(result),encoding="utf-8")
    return result

def report_markdown(data):
    lines=["# SLO capacity grid",f"Backend: {data['backend']}; status: {data['status']}",
           "Mock service results are scheduler simulation, not GPU model performance." if data["backend"]=="mock" else "In-process PyTorch inference; not HTTP server throughput.",
           f"Gate: SLO success >= {data['min_slo_pct']}%, rejection <= {data['max_reject_pct']}%, no failures, successful scheduled P95 <= {data['base_config']['slo_ms']} ms.",
           "", "| Workers | Exploratory target rps | Confirmed target rps | Holdout passes | Grid ceiling hit | Grid rate ratio |",
           "|---:|---:|---:|---:|---|---:|"]
    def fmt(v):return "N/A" if v is None else f"{v:.3g}"
    for r in data["capacities"]:
        lines.append(f"| {r['workers']} | {fmt(r['exploratory_rate_rps'])} | {fmt(r['confirmed_tested_rate_rps'])} | "
                     f"{r['holdout_passes']}/{r['holdout_trials']} | {r['grid_ceiling_hit']} | {fmt(r['grid_rate_ratio'])} |")
    lines+=["","Highest tested passing target is not maximum sustainable capacity. A grid ceiling is right-censored. Failed confirmation leaves capacity unconfirmed.",
            "Process CPU time includes scheduler/worker threads during the measurement window, not energy. Service occupancy is wall time, not hardware utilization."]
    return "\n".join(lines)+"\n"

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--backend",choices=["mock","torch"],default="torch")
    p.add_argument("--device",choices=["cpu","cuda"],required=True)
    p.add_argument("--rates",nargs="+",type=float,default=[100,250,450,650,850])
    p.add_argument("--workers",nargs="+",type=int,default=[1,2])
    p.add_argument("--duration",type=float,default=3)
    p.add_argument("--holdout-duration",type=float,default=5)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--holdout-repeats",type=int,default=2)
    p.add_argument("--max-batch",type=int,default=4)
    p.add_argument("--batch-wait-ms",type=float,default=2)
    p.add_argument("--queue-capacity",type=int,default=16)
    p.add_argument("--slo-ms",type=float,default=100)
    p.add_argument("--min-slo",type=float,default=95)
    p.add_argument("--max-reject",type=float,default=1)
    p.add_argument("--sample-interval",type=float,default=.5)
    p.add_argument("--precision",choices=["fp32","amp-fp16","amp-bf16"],default="fp32")
    p.add_argument("--output",required=True)
    args=p.parse_args()
    try:
        if args.backend=="torch":
            from .workload import import_torch,resolve_device
            from .config import BenchmarkConfig
            resolve_device(BenchmarkConfig(device=args.device,precision=args.precision),import_torch())
        base=InferenceConfig(backend=args.backend,device=args.device,precision=args.precision,
            clients=1,max_batch=args.max_batch,batch_wait_ms=args.batch_wait_ms,queue_capacity=args.queue_capacity,
            slo_ms=args.slo_ms,sample_interval=args.sample_interval)
        data=scale(base,args.rates,args.workers,args.duration,args.holdout_duration,args.repeats,args.holdout_repeats,
                   args.min_slo,args.max_reject,args.output)
        print(json.dumps({"status":data["status"],"capacities":data["capacities"]},indent=2))
        return 0 if data["status"]=="complete" else 2
    except (RuntimeError,ValueError,OSError) as exc:
        p.error(str(exc))

if __name__=="__main__":
    raise SystemExit(main())


