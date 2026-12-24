"""FP32 input pipeline experiments with synchronized, non-overlapping phase timings."""
from dataclasses import dataclass, asdict, replace
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
from statistics import mean, median
import time
import uuid
from .config import BenchmarkConfig
from .dataset import RecordDataset, load_manifest
from .hardware import inspect_hardware
from .metrics import summarize, percentile
from .monitor import ResourceMonitor
from .workload import import_torch, resolve_device, make_model

@dataclass(frozen=True)
class PipelineConfig:
    source: str = "disk"
    device: str = "auto"
    workload: str = "training"
    batch_size: int = 32
    warmup: int = 5
    steps: int = 30
    seed: int = 42
    threads: int = 4
    workers: int = 0
    prefetch: int = 2
    pin_memory: bool = False
    shuffle: bool = False
    sample_interval: float = 1.0

    def __post_init__(self):
        BenchmarkConfig(workload=self.workload, device=self.device, batch_size=self.batch_size,
                        warmup=self.warmup, steps=self.steps, seed=self.seed, threads=self.threads,
                        sample_interval=self.sample_interval)
        if self.source not in ("disk", "ram"):
            raise ValueError("source must be disk or ram")
        if not 0 <= self.workers <= 16 or not 1 <= self.prefetch <= 16:
            raise ValueError("workers must be 0-16; prefetch must be 1-16")
        if self.device == "cpu" and self.pin_memory:
            raise ValueError("pin_memory is only benchmarked with CUDA")

def summarize_phases(rows, batch_size, elapsed, device):
    result = summarize([r["total_ms"] for r in rows], batch_size, elapsed)
    for phase in ("load", "transfer", "compute"):
        values = [r[phase + "_ms"] for r in rows]
        result[f"mean_{phase}_ms"] = mean(values)
        result[f"p95_{phase}_ms"] = percentile(values, 95)
        result[f"{phase}_share_pct"] = sum(values) / (elapsed * 1000) * 100
    result["device_phase_note"] = "transfer is zero on CPU; segments are synchronized on CUDA"
    return result

def run_pipeline(root, cfg):
    torch = import_torch()
    device = torch.device(resolve_device(BenchmarkConfig(device=cfg.device), torch))
    if cfg.pin_memory and device.type != "cuda":
        raise ValueError("pin_memory is only benchmarked with CUDA")
    manifest = load_manifest(root)
    required = (cfg.warmup + cfg.steps) * cfg.batch_size
    if required > manifest["records"]:
        raise ValueError(f"Dataset must contain at least {required} records for full batches")
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(cfg.threads)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
        torch.cuda.empty_cache()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    model = make_model(torch, device)
    model.train(cfg.workload == "training")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01) if cfg.workload == "training" else None
    loss_fn = torch.nn.CrossEntropyLoss()
    start = time.perf_counter()
    dataset = RecordDataset(root, cfg.source)
    dataset_init_ms = (time.perf_counter() - start) * 1000
    generator = torch.Generator().manual_seed(cfg.seed)
    options = {"batch_size": cfg.batch_size, "shuffle": cfg.shuffle, "drop_last": True,
               "num_workers": cfg.workers, "pin_memory": cfg.pin_memory, "generator": generator}
    if cfg.workers:
        options["prefetch_factor"] = cfg.prefetch
        options["multiprocessing_context"] = "spawn"
    loader = torch.utils.data.DataLoader(dataset, **options)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    hardware = inspect_hardware()
    sync()
    monitor = ResourceMonitor(cfg.sample_interval)
    rows = []
    iterator = None
    last = None
    first_batch_ms = None
    try:
        start = time.perf_counter()
        iterator = iter(loader)
        iterator_init_ms = (time.perf_counter() - start) * 1000

        def step():
            t0 = time.perf_counter()
            x, y = next(iterator)
            t1 = time.perf_counter()
            if device.type == "cuda":
                x = x.to(device, non_blocking=cfg.pin_memory)
                y = y.to(device, non_blocking=cfg.pin_memory)
                sync()
            t2 = time.perf_counter()
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                value = loss_fn(model(x), y)
                value.backward()
                optimizer.step()
                value = value.detach()
            else:
                with torch.inference_mode():
                    value = model(x)
            sync()
            t3 = time.perf_counter()
            return {"load_ms": (t1-t0)*1000,
                    "transfer_ms": (t2-t1)*1000 if device.type == "cuda" else 0.0,
                    "compute_ms": (t3-t2)*1000, "total_ms": (t3-t0)*1000}, value

        for i in range(cfg.warmup):
            row, last = step()
            if i == 0:
                first_batch_ms = row["load_ms"]
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        monitor.start()
        start = time.perf_counter()
        try:
            for i in range(cfg.steps):
                row, last = step()
                if first_batch_ms is None:
                    first_batch_ms = row["load_ms"]
                rows.append({"iteration": i + 1, **row})
            elapsed = time.perf_counter() - start
        finally:
            samples = monitor.stop()
        summary = summarize_phases(rows, cfg.batch_size, elapsed, device.type)
        summary["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        valid = bool(torch.isfinite(last).all().item()) and all(
            bool(torch.isfinite(p).all().item()) for p in model.parameters())
        return {"schema_version": 1, "run_id": uuid.uuid4().hex,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "config": asdict(cfg), "dataset": manifest, "device": device.type,
                "precision": "fp32", "hardware": hardware, "summary": summary,
                "startup": {"dataset_init_ms": dataset_init_ms, "iterator_init_ms": iterator_init_ms,
                            "first_batch_load_ms": first_batch_ms},
                "valid": valid, "phases": rows, "resource_samples": samples}
    finally:
        # Drop iterator before dataset; its destructor shuts down worker processes.
        del iterator
        del loader
        dataset.close()

def export_pipeline(result, output):
    folder = Path(output) / result["run_id"]
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "pipeline.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    with (folder / "phases.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(result["phases"][0]))
        writer.writeheader()
        writer.writerows(result["phases"])
    return folder

def sweep_pipeline(root, base, sources, workers, prefetches, pins, repeats, output, runner=run_pipeline):
    if repeats < 1 or not all((sources, workers, prefetches, pins)):
        raise ValueError("nonempty settings and positive repeats required")
    if any(len(set(values)) != len(values) for values in (sources, workers, prefetches, pins)):
        raise ValueError("duplicate sweep settings")
    configs = [replace(base, source=s, workers=w, prefetch=p, pin_memory=pin)
               for s in sources for w in workers for p in (prefetches if w else [2]) for pin in pins]
    folder = Path(output) / ("pipeline-sweep-" + uuid.uuid4().hex)
    folder.mkdir(parents=True, exist_ok=False)
    attempts, rows = [], []
    by_config = {cfg: [] for cfg in configs}
    for i in range(repeats):
        for cfg in configs if i % 2 == 0 else list(reversed(configs)):
            attempt = {"config": asdict(cfg), "repeat": i + 1}
            try:
                result = runner(root, cfg)
                path = export_pipeline(result, folder / "runs")
                attempt["path"] = path.relative_to(folder).as_posix()
                attempt["status"] = "ok" if result["valid"] else "invalid"
                if result["valid"]:
                    by_config[cfg].append(result["summary"])
            except (RuntimeError, ValueError, OSError) as exc:
                attempt.update(status="failed", error=str(exc))
            attempts.append(attempt)
    metrics = ("throughput_samples_s", "mean_load_ms", "mean_transfer_ms", "mean_compute_ms",
               "p95_batch_latency_ms", "load_share_pct", "transfer_share_pct", "compute_share_pct")
    for cfg in configs:
        valid = by_config[cfg]
        rows.append({"source": cfg.source, "workers": cfg.workers,
                     "prefetch": cfg.prefetch if cfg.workers else None, "pin_memory": cfg.pin_memory,
                     "valid_trials": len(valid), "requested_trials": repeats,
                     **{key: median(s[key] for s in valid) if valid else None for key in metrics}})
    status = "complete" if all(a["status"] == "ok" for a in attempts) else (
        "partial" if any(r["valid_trials"] for r in rows) else "failed")
    data = {"status": status, "base_config": asdict(base), "aggregates": rows, "attempts": attempts}
    (folder / "sweep.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    with (folder / "sweep.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Input pipeline sweep", "", f"Status: {status}", "",
             "| Source | Workers | Prefetch | Pin | Valid | Samples/s | Load ms | Transfer ms | Compute ms |",
             "|---|---:|---:|---|---:|---:|---:|---:|---:|"]
    def fmt(x):
        return "N/A" if x is None else f"{x:.2f}"
    for r in rows:
        lines.append(f"| {r['source']} | {r['workers']} | {r['prefetch'] or 'N/A'} | {r['pin_memory']} | {r['valid_trials']}/{repeats} | " +
                     " | ".join(fmt(r[k]) for k in metrics[:4]) + " |")
    lines += ["", "Median across valid trials. Loading is exposed wait at next(iterator), not total worker preprocessing time. No cold-cache claim."]
    (folder / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return folder, data

