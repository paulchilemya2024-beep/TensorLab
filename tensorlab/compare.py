"""Paired, alternating precision experiments with per-run artifacts."""
import csv
import json
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
import uuid
from .report import export_result
from .workload import run_benchmark

def _ratio(numerator, denominator):
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return numerator / denominator

def _median(values):
    values = [v for v in values if v is not None]
    return median(values) if values else None

def paired_metrics(baseline, candidate):
    a, b = baseline["summary"], candidate["summary"]
    memory_ratio = _ratio(b["cuda_peak_allocated_bytes"], a["cuda_peak_allocated_bytes"])
    return {"fp32_throughput": a["throughput_samples_s"],
            "amp_throughput": b["throughput_samples_s"],
            "throughput_speedup": _ratio(b["throughput_samples_s"], a["throughput_samples_s"]),
            "fp32_p95_ms": a["p95_batch_latency_ms"],
            "amp_p95_ms": b["p95_batch_latency_ms"],
            "p95_latency_speedup": _ratio(a["p95_batch_latency_ms"], b["p95_batch_latency_ms"]),
            "fp32_peak_allocated_bytes": a["cuda_peak_allocated_bytes"],
            "amp_peak_allocated_bytes": b["cuda_peak_allocated_bytes"],
            "memory_savings_pct": (1 - memory_ratio) * 100 if memory_ratio is not None else None}

METRICS = ("fp32_throughput", "amp_throughput", "throughput_speedup", "fp32_p95_ms",
           "amp_p95_ms", "p95_latency_speedup", "fp32_peak_allocated_bytes",
           "amp_peak_allocated_bytes", "memory_savings_pct")

def compare(config, batch_sizes, repeats, precision, output, runner=run_benchmark):
    if precision not in ("amp-fp16", "amp-bf16"):
        raise ValueError("comparison candidate must be amp-fp16 or amp-bf16")
    if not batch_sizes or any(b <= 0 for b in batch_sizes) or len(set(batch_sizes)) != len(batch_sizes):
        raise ValueError("batch sizes must be positive and unique")
    if repeats < 1:
        raise ValueError("repeats must be positive")
    replace(config, precision=precision)  # validate before writing anything
    folder = Path(output) / ("comparison-" + uuid.uuid4().hex)
    folder.mkdir(parents=True, exist_ok=False)
    attempts, aggregates, paired_trials = [], [], []
    for batch in batch_sizes:
        pairs = []
        for repeat in range(repeats):
            results = {}
            order = ("fp32", precision) if repeat % 2 == 0 else (precision, "fp32")
            for mode in order:
                attempt = {"batch_size": batch, "repeat": repeat + 1, "precision": mode}
                try:
                    result = runner(replace(config, batch_size=batch, precision=mode))
                    path = export_result(result, folder / "runs")
                    attempt["path"] = path.relative_to(folder).as_posix()
                    if not result["validation"]["valid_for_comparison"]:
                        attempt.update(status="invalid", error="Nonfinite result or skipped optimizer update")
                    else:
                        attempt["status"] = "ok"
                        results[mode] = result
                except (RuntimeError, ValueError) as exc:
                    attempt.update(status="failed", error=str(exc))
                attempts.append(attempt)
            if len(results) == 2:
                if results["fp32"]["device"] != results[precision]["device"]:
                    raise RuntimeError("Precision comparison resolved to different devices")
                metrics = paired_metrics(results["fp32"], results[precision])
                pairs.append(metrics)
                paired_trials.append({"batch_size": batch, "repeat": repeat + 1, **metrics})
        row = {"batch_size": batch, "valid_pairs": len(pairs), "requested_pairs": repeats}
        row.update({key: _median([pair[key] for pair in pairs]) for key in METRICS})
        aggregates.append(row)
    status = "complete" if all(a["status"] == "ok" for a in attempts) else (
        "partial" if any(row["valid_pairs"] for row in aggregates) else "failed")
    data = {"schema_version": 1, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "status": status, "candidate": precision, "workload": config.workload,
            "requested_device": config.device, "config": asdict(config), "aggregates": aggregates,
            "paired_trials": paired_trials, "attempts": attempts}
    (folder / "comparison.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    with (folder / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(aggregates[0]))
        writer.writeheader()
        writer.writerows(aggregates)
    def fmt(value):
        return "N/A" if value is None else f"{value:.2f}"
    lines = ["# Precision comparison", "", f"Status: {status}; workload: {config.workload}; candidate: {precision}",
             "", "| Batch | Valid pairs | FP32 samples/s | AMP samples/s | Throughput speedup | P95 speedup | Allocated memory savings % |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    for row in aggregates:
        lines.append(f"| {row['batch_size']} | {row['valid_pairs']}/{repeats} | " +
                     " | ".join(fmt(row[key]) for key in ("fp32_throughput", "amp_throughput",
                         "throughput_speedup", "p95_latency_speedup", "memory_savings_pct")) + " |")
    lines += ["", "Median of completed matched pairs; ratios above 1 mean AMP is faster. Negative memory savings indicate higher AMP allocation.",
              "Serial synchronized batches; no accuracy or convergence claim. Failed/invalid attempts are excluded and retained in comparison.json."]
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder, data


