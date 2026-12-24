"""Bounded in-process inference scheduler and load generator."""
from contextlib import nullcontext
from dataclasses import dataclass, asdict, replace, field
from datetime import datetime, timezone
from queue import Queue, Empty, Full
from statistics import mean, median
import csv
import json
import math
from pathlib import Path
import threading
import time
import uuid

from .config import BenchmarkConfig
from .hardware import inspect_hardware
from .metrics import percentile
from .monitor import ResourceMonitor
from .workload import import_torch, resolve_device, make_model

@dataclass(frozen=True)
class InferenceConfig:
    backend: str = "torch"
    device: str = "auto"
    precision: str = "fp32"
    requests: int = 200
    clients: int = 4
    workers: int = 1
    max_batch: int = 4
    batch_wait_ms: float = 2.0
    queue_capacity: int = 64
    arrival_rate: float | None = None
    admission_timeout_ms: float = 1000.0
    slo_ms: float = 100.0
    warmup: int = 3
    threads: int = 2
    seed: int = 42
    sample_interval: float = 1.0
    mock_base_ms: float = 3.0
    mock_item_ms: float = 1.0

    def __post_init__(self):
        BenchmarkConfig(device=self.device, precision=self.precision, threads=self.threads,
                        seed=self.seed, sample_interval=self.sample_interval)
        if self.backend not in ("torch", "mock"):
            raise ValueError("backend must be torch or mock")
        if self.backend == "mock" and (self.device == "cuda" or self.precision != "fp32"):
            raise ValueError("mock backend is CPU scheduler simulation only, not CUDA or AMP")
        if not 1 <= self.requests <= 50000 or not 1 <= self.clients <= 64 or not 1 <= self.workers <= 8:
            raise ValueError("requests 1-50000, clients 1-64, workers 1-8 required")
        if not 1 <= self.max_batch <= 256 or not 1 <= self.queue_capacity <= 10000:
            raise ValueError("max_batch 1-256 and queue_capacity 1-10000 required")
        if not 0 <= self.warmup <= 100:
            raise ValueError("warmup must be 0-100")
        for name in ("batch_wait_ms","admission_timeout_ms","slo_ms","mock_base_ms","mock_item_ms"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 60000:
                raise ValueError(f"{name} must be finite and between 0 and 60000")
        if self.slo_ms <= 0:
            raise ValueError("SLO must be positive")
        if self.arrival_rate is not None:
            if not math.isfinite(self.arrival_rate) or not 0 < self.arrival_rate <= 100000:
                raise ValueError("arrival rate must be positive and <= 100000")
            if self.clients != 1:
                raise ValueError("open-loop rate uses one producer; set clients=1")
            if self.requests / self.arrival_rate > 600:
                raise ValueError("open-loop scheduled duration must be <= 600 seconds")

@dataclass
class Request:
    id: int
    submitted: float
    scheduled: float | None = None
    done: threading.Event = field(default_factory=threading.Event)

class MockBackend:
    """Real scheduler timing with an explicitly simulated service duration."""
    device = "simulation"
    def __init__(self, cfg):
        self.cfg = cfg
    def execute(self, count):
        time.sleep((self.cfg.mock_base_ms + self.cfg.mock_item_ms * count) / 1000)

class TorchBackend:
    """One read-only model and input buffer per worker, with one CUDA stream per replica."""
    def __init__(self, cfg, torch, device):
        self.torch = torch
        self.device = device
        self.model = make_model(torch, torch.device(device)).eval()
        self.inputs = torch.randn(cfg.max_batch,3,32,32, device=device, dtype=torch.float32)
        self.dtype = {"fp32": None, "amp-fp16": torch.float16, "amp-bf16": torch.bfloat16}[cfg.precision]
        self.stream = torch.cuda.Stream(device=device) if device == "cuda" else None
        if self.stream is not None:
            # All initialization uses the main thread's default stream; establish a dependency.
            self.stream.wait_stream(torch.cuda.current_stream(device))

    def execute(self, count):
        torch = self.torch
        context = torch.cuda.stream(self.stream) if self.stream is not None else nullcontext()
        amp = torch.autocast(self.device, dtype=self.dtype) if self.dtype is not None else nullcontext()
        with context, torch.inference_mode(), amp:
            output = self.model(self.inputs[:count])
        if self.stream is not None:
            self.stream.synchronize()
        # Do not perform a CPU output copy; this is an in-process compute benchmark.
        return output

def _make_backends(cfg):
    if cfg.backend == "mock":
        return [MockBackend(cfg) for _ in range(cfg.workers)], "simulation", None
    torch = import_torch()
    device = resolve_device(BenchmarkConfig(device=cfg.device, precision=cfg.precision), torch)
    torch.set_num_threads(cfg.threads)
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    backends = []
    for _ in range(cfg.workers):
        torch.manual_seed(cfg.seed)
        backends.append(TorchBackend(cfg, torch, device))
    return backends, device, torch

def _percent(values, q):
    return percentile(values,q) if values else None

def summarize_requests(rows, batches, elapsed, slo_ms, target_rate=None):
    ok = [r for r in rows if r["status"] == "ok"]
    rejected = sum(r["status"]=="rejected" for r in rows)
    failed = sum(r["status"]=="failed" for r in rows)
    latency = [r["latency_ms"] for r in ok]
    sizes = [b["size"] for b in batches]
    lags = [r["arrival_lag_ms"] for r in rows if r["arrival_lag_ms"] is not None]
    scheduled = [r["scheduled_latency_ms"] for r in ok if r["scheduled_latency_ms"] is not None]
    good = sum((r["scheduled_latency_ms"] if r["scheduled_latency_ms"] is not None else r["latency_ms"]) <= slo_ms for r in ok)
    return {"attempted":len(rows), "completed":len(ok), "failed":failed, "rejected":rejected,
            "elapsed_s":elapsed, "target_arrival_rps":target_rate,
            "attempted_rps":len(rows)/elapsed, "completed_rps":len(ok)/elapsed,
            "rejection_pct":100*rejected/len(rows), "failure_pct":100*failed/len(rows),
            "p50_latency_ms":_percent(latency,50), "p95_latency_ms":_percent(latency,95),
            "p99_latency_ms":_percent(latency,99),
            "p95_queue_ms":_percent([r["queue_ms"] for r in ok],95),
            "p95_service_ms":_percent([r["service_ms"] for r in ok],95),
            "p95_arrival_lag_ms":_percent(lags,95),
            "p95_scheduled_latency_ms":_percent(scheduled,95),
            "mean_batch_size":mean(sizes) if sizes else None,
            "max_observed_batch":max(sizes) if sizes else None,
            "batches":len(batches), "slo_ms":slo_ms,
            "slo_success_pct_all_attempts":100*good/len(rows)}

def run_inference(cfg, backends=None, collect_resources=True):
    custom = backends is not None
    if custom:
        if len(backends) != cfg.workers:
            raise ValueError("backend count must equal workers")
        device, torch = "test", None
    else:
        backends, device, torch = _make_backends(cfg)
    for backend in backends:
        for _ in range(cfg.warmup):
            backend.execute(cfg.max_batch)
    if torch is not None and device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    # Validate actual model outputs outside the measured window.
    if torch is not None:
        for backend in backends:
            out = backend.execute(1)
            if not bool(torch.isfinite(out).all().item()):
                raise RuntimeError("Nonfinite model output during preflight")
    hardware = inspect_hardware() if collect_resources else {}
    monitor = ResourceMonitor(cfg.sample_interval)
    queue = Queue(maxsize=cfg.queue_capacity)
    rows, batches = [], []
    lock = threading.Lock()
    stop = object()
    gate = threading.Event()

    def record(req, status, end, start=None, worker=None, batch_id=None, error=None):
        row = {"request_id":req.id, "status":status, "worker":worker, "batch_id":batch_id,
               "latency_ms":(end-req.submitted)*1000,
               "queue_ms":(start-req.submitted)*1000 if start is not None else None,
               "service_ms":(end-start)*1000 if start is not None else None,
               "arrival_lag_ms":max(0.0,(req.submitted-req.scheduled)*1000) if req.scheduled is not None else None,
               "scheduled_latency_ms":(end-req.scheduled)*1000 if req.scheduled is not None else None,
               "error":error}
        with lock:
            rows.append(row)
        req.done.set()

    def worker(index):
        backend = backends[index]
        number = 0
        while True:
            first = queue.get()
            if first is stop:
                queue.task_done()
                return
            batch = [first]
            deadline = time.perf_counter() + cfg.batch_wait_ms/1000
            while len(batch) < cfg.max_batch:
                try:
                    wait = deadline-time.perf_counter()
                    next_req = queue.get(timeout=wait) if wait>0 else queue.get_nowait()
                except Empty:
                    break
                batch.append(next_req)
            number += 1
            batch_id = f"{index}-{number}"
            start = time.perf_counter()
            status, error = "ok", None
            try:
                backend.execute(len(batch))
            except Exception as exc:
                status, error = "failed", str(exc)[:500]
            end = time.perf_counter()
            with lock:
                batches.append({"batch_id":batch_id,"worker":index,"size":len(batch),
                                "status":status,"service_ms":(end-start)*1000})
            for req in batch:
                record(req,status,end,start,index,batch_id,error)
                queue.task_done()

    def submit(id, scheduled=None, block=True):
        req = Request(id,time.perf_counter(),scheduled)
        try:
            if block:
                queue.put(req,timeout=cfg.admission_timeout_ms/1000)
            else:
                queue.put_nowait(req)
        except Full:
            record(req,"rejected",time.perf_counter(),error="bounded queue full")
        return req

    def client(index):
        gate.wait()
        for id in range(index,cfg.requests,cfg.clients):
            submit(id).done.wait()

    workers = [threading.Thread(target=worker,args=(i,),name=f"inference-worker-{i}") for i in range(cfg.workers)]
    clients = [threading.Thread(target=client,args=(i,),name=f"client-{i}") for i in range(cfg.clients)] if cfg.arrival_rate is None else []
    for thread in workers+clients:
        thread.start()
    if collect_resources:
        monitor.start()
    start = time.perf_counter()
    cpu_start = time.process_time()
    try:
        gate.set()
        if cfg.arrival_rate is not None:
            for i in range(cfg.requests):
                deadline = start+i/cfg.arrival_rate
                remaining = deadline-time.perf_counter()
                if remaining>0:
                    time.sleep(remaining)
                submit(i,deadline,block=False)
        else:
            for thread in clients:
                thread.join()
        queue.join()
        elapsed = time.perf_counter()-start
        cpu_elapsed = max(0,time.process_time()-cpu_start)
    finally:
        for _ in workers:
            queue.put(stop)
        for thread in workers:
            thread.join()
        samples = monitor.stop() if collect_resources else []
    rows.sort(key=lambda row:row["request_id"])
    if len(rows) != cfg.requests or len({r["request_id"] for r in rows}) != cfg.requests:
        raise RuntimeError("Scheduler accounting invariant violated")
    summary = summarize_requests(rows,batches,elapsed,cfg.slo_ms,cfg.arrival_rate)
    summary["process_cpu_seconds"] = cpu_elapsed
    summary["process_cpu_seconds_per_request"] = cpu_elapsed/summary["completed"] if summary["completed"] else None
    summary["worker_service_occupancy_pct"] = sum(b["service_ms"] for b in batches)/(elapsed*1000*cfg.workers)*100
    summary["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated() if torch is not None and device=="cuda" else None
    summary["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved() if torch is not None and device=="cuda" else None
    return {"schema_version":1,"run_id":uuid.uuid4().hex,"timestamp_utc":datetime.now(timezone.utc).isoformat(),
            "config":asdict(cfg),"device":device,"backend":"custom-test" if custom else cfg.backend,
            "hardware":hardware,"summary":summary,"requests":rows,"batches":batches,"resource_samples":samples,
            "scope":"in_process_compute" if torch is not None else "scheduler_simulation_or_test"}

def _write_csv(path, rows):
    if rows:
        with path.open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

def export_inference(result, output):
    folder=Path(output)/result["run_id"]
    folder.mkdir(parents=True,exist_ok=False)
    (folder/"inference.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    _write_csv(folder/"requests.csv",result["requests"])
    _write_csv(folder/"batches.csv",result["batches"])
    _write_csv(folder/"summary.csv",[result["summary"]])
    return folder

def sweep_inference(base, clients, workers, batches, rates, repeats, output, runner=run_inference):
    if repeats<1 or not all((clients,workers,batches)):
        raise ValueError("nonempty sweep settings and positive repeats required")
    for values in (clients,workers,batches,rates):
        if len(set(values))!=len(values):
            raise ValueError("duplicate sweep settings")
    configs=[replace(base,clients=c,workers=w,max_batch=b,arrival_rate=r)
             for c in ([1] if rates else clients) for w in workers for b in batches for r in (rates or [None])]
    folder=Path(output)/("inference-sweep-"+uuid.uuid4().hex)
    folder.mkdir(parents=True,exist_ok=False)
    attempts, runs=[], {cfg:[] for cfg in configs}
    for i in range(repeats):
        for cfg in configs if i%2==0 else list(reversed(configs)):
            attempt={"config":asdict(cfg),"repeat":i+1}
            try:
                result=runner(cfg)
                path=export_inference(result,folder/"runs")
                attempt["path"]=path.relative_to(folder).as_posix()
                summary=result["summary"]
                attempt["status"]="ok" if not summary["failed"] else "service-errors"
                # Rejections are a genuine overload outcome and remain in statistics.
                runs[cfg].append(summary)
            except (RuntimeError,ValueError,OSError) as exc:
                attempt.update(status="failed",error=str(exc))
            attempts.append(attempt)
    metrics=("completed_rps","attempted_rps","p50_latency_ms","p95_latency_ms","p99_latency_ms",
             "p95_queue_ms","p95_service_ms","mean_batch_size","rejection_pct","failure_pct",
             "slo_success_pct_all_attempts")
    rows=[]
    for cfg in configs:
        observed=runs[cfg]
        row={"clients":cfg.clients,"workers":cfg.workers,"max_batch":cfg.max_batch,
             "arrival_rate":cfg.arrival_rate,"observed_trials":len(observed),"requested_trials":repeats}
        for key in metrics:
            values=[r[key] for r in observed if r[key] is not None]
            row[key]=median(values) if values else None
        rows.append(row)
    status="complete" if all(a["status"]=="ok" for a in attempts) else ("partial" if any(r["observed_trials"] for r in rows) else "failed")
    data={"status":status,"backend":base.backend,"base_config":asdict(base),"aggregates":rows,"attempts":attempts}
    (folder/"sweep.json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    _write_csv(folder/"sweep.csv",rows)
    def fmt(v): return "N/A" if v is None else f"{v:.2f}"
    lines=["# Concurrent inference sweep","",f"Backend: {base.backend}; status: {status}",
           "Mock results measure a simulated service, not ML/GPU performance." if base.backend=="mock" else "Torch runs are in-process; no network or serialization.",
           "", "| Clients | Workers | Max batch | Target rps | Observed trials | Completed rps | P95 ms | Reject % | SLO % |",
           "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['clients']} | {row['workers']} | {row['max_batch']} | {fmt(row['arrival_rate'])} | {row['observed_trials']}/{repeats} | "
                     +" | ".join(fmt(row[k]) for k in ("completed_rps","p95_latency_ms","rejection_pct","slo_success_pct_all_attempts"))+" |")
    lines+=["","Medians of trial metrics; latency percentiles only include successful requests. SLO success denominator includes all attempts."]
    (folder/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return folder,data



