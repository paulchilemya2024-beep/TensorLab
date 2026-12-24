"""Separate diagnostic profiling, never used as baseline benchmark timing."""
import argparse
import cProfile
import csv
import io
import json
from pathlib import Path
import pstats
import random
from .config import BenchmarkConfig
from .dataset import RecordDataset
from .workload import import_torch,resolve_device,make_model

def _csv(path,rows):
    if not rows:return
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def storage_profile(dataset,reads,access,output,seed=42):
    records=RecordDataset(dataset,"disk")
    if not 1<=reads<=len(records) or access not in ("random","sequential"):
        records.close();raise ValueError("Invalid record count or access mode")
    indices=list(range(reads))
    if access=="random":random.Random(seed).shuffle(indices)
    folder=Path(output);folder.mkdir(parents=True,exist_ok=False)
    def work():
        for index in indices: records.record(index)
    profiler=cProfile.Profile()
    try:profiler.runcall(work)
    finally:records.close()
    profiler.dump_stats(str(folder/"storage.prof"))
    stream=io.StringIO()
    stats=pstats.Stats(profiler,stream=stream).strip_dirs().sort_stats("cumulative")
    stats.print_stats(30)
    (folder/"profile.txt").write_text(stream.getvalue(),encoding="utf-8")
    rows=[]
    for (filename,line,function),(primitive,calls,self_s,cumulative_s,_) in stats.stats.items():
        rows.append({"file":filename,"line":line,"function":function,"primitive_calls":primitive,
                     "calls":calls,"self_seconds":self_s,"cumulative_seconds":cumulative_s})
    rows.sort(key=lambda x:x["cumulative_seconds"],reverse=True)
    _csv(folder/"functions.csv",rows)
    result={"mode":"storage-python","reads":reads,"access":access,"seed":seed,
            "scope":"single-thread buffered record reading; profiler overhead included",
            "profiled_seconds":stats.total_tt,"functions":len(rows)}
    (folder/"profile.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result

def torch_profile(device,workload,batch_size,steps,warmup,threads,output,seed=42):
    cfg=BenchmarkConfig(device=device,workload=workload,batch_size=batch_size,steps=steps,warmup=warmup,threads=threads,seed=seed)
    if steps>100 or batch_size>256: raise ValueError("Profiling limited to 100 steps and batch 256")
    torch=import_torch()
    device=resolve_device(cfg,torch)
    torch.manual_seed(seed);torch.set_num_threads(threads)
    if device=="cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=make_model(torch,torch.device(device))
    model.train(workload=="training")
    x=torch.randn(batch_size,3,32,32,device=device)
    y=torch.randint(0,10,(batch_size,),device=device)
    opt=torch.optim.SGD(model.parameters(),lr=.01) if workload=="training" else None
    def step():
        if opt is not None:
            opt.zero_grad(set_to_none=True)
            loss=torch.nn.functional.cross_entropy(model(x),y)
            loss.backward();opt.step()
            result=loss.detach()
        else:
            with torch.inference_mode():result=model(x)
        if device=="cuda":torch.cuda.synchronize()
        return result
    for _ in range(warmup):step()
    folder=Path(output);folder.mkdir(parents=True,exist_ok=False)
    activities=[torch.profiler.ProfilerActivity.CPU]
    if device=="cuda":activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities,record_shapes=True,profile_memory=True) as prof:
        for _ in range(steps):
            with torch.profiler.record_function("tensorlab_fp32_"+workload):
                last=step()
            prof.step()
    if not bool(torch.isfinite(last).all().item()):
        raise RuntimeError("Nonfinite profiled output")
    prof.export_chrome_trace(str(folder/"trace.json"))
    averages=prof.key_averages()
    (folder/"operators.txt").write_text(averages.table(sort_by="self_cpu_time_total",row_limit=30),encoding="utf-8")
    rows=[{"operator":e.key,"calls":e.count,"self_cpu_us":e.self_cpu_time_total,
           "total_cpu_us":e.cpu_time_total,
           "self_device_us":getattr(e,"self_device_time_total",None) if device=="cuda" else None,
           "self_cpu_memory_bytes":e.self_cpu_memory_usage} for e in averages]
    _csv(folder/"operators.csv",rows)
    result={"mode":"torch-profiler","device":device,"workload":workload,"precision":"fp32",
            "batch_size":batch_size,"steps":steps,"warmup":warmup,"threads":threads,"seed":seed,
            "scope":"profiled operator diagnostics; overhead means timings cannot be compared to unprofiled benchmarks"}
    (folder/"profile.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result

def main():
    p=argparse.ArgumentParser()
    commands=p.add_subparsers(dest="mode",required=True)
    s=commands.add_parser("storage")
    s.add_argument("--dataset",required=True);s.add_argument("--reads",type=int,default=8192)
    s.add_argument("--access",choices=["random","sequential"],default="random")
    s.add_argument("--output",required=True)
    t=commands.add_parser("torch")
    t.add_argument("--device",choices=["cpu","cuda"],required=True)
    t.add_argument("--workload",choices=["inference","training"],default="inference")
    t.add_argument("--batch-size",type=int,default=16);t.add_argument("--steps",type=int,default=10)
    t.add_argument("--warmup",type=int,default=3);t.add_argument("--threads",type=int,default=2)
    t.add_argument("--output",required=True)
    args=p.parse_args()
    try:
        result=storage_profile(args.dataset,args.reads,args.access,args.output) if args.mode=="storage" else torch_profile(
            args.device,args.workload,args.batch_size,args.steps,args.warmup,args.threads,args.output)
        print(json.dumps(result,indent=2))
        return 0
    except (RuntimeError,ValueError,OSError) as exc:p.error(str(exc))

if __name__=="__main__":
    raise SystemExit(main())

