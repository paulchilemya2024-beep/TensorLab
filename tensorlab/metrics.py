import math
from statistics import mean

def percentile(values, q):
    """Linear interpolation between sorted samples."""
    if not values or not 0 <= q <= 100:
        raise ValueError("nonempty values and percentile between 0 and 100 required")
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q / 100
    lo, hi = math.floor(rank), math.ceil(rank)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)

def summarize(latencies_ms, batch_size, elapsed_s):
    if not latencies_ms or elapsed_s <= 0 or batch_size <= 0:
        raise ValueError("positive measurement window and batch size required")
    return {
        "iterations": len(latencies_ms),
        "samples": len(latencies_ms) * batch_size,
        "elapsed_s": elapsed_s,
        "throughput_samples_s": len(latencies_ms) * batch_size / elapsed_s,
        "mean_batch_latency_ms": mean(latencies_ms),
        "p50_batch_latency_ms": percentile(latencies_ms, 50),
        "p95_batch_latency_ms": percentile(latencies_ms, 95),
        "p99_batch_latency_ms": percentile(latencies_ms, 99)
    }

