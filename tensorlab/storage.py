"""Buffered file-read experiment; not a cold-cache or raw-device test."""
import csv
import json
from pathlib import Path
import random
from statistics import median
import time
import uuid
from .dataset import load_manifest, DATA_FILE, RECORD_BYTES
from .metrics import percentile

def benchmark_storage(root, reads=2048, repeats=3, seed=42, output="results"):
    manifest = load_manifest(root)
    if not 1 <= reads <= manifest["records"] or repeats < 1:
        raise ValueError("reads must fit dataset; repeats must be positive")
    rows = []
    for trial in range(repeats):
        sequential = list(range(reads))
        shuffled = sequential.copy()
        random.Random(seed + trial).shuffle(shuffled)
        indices = {"sequential": sequential, "random": shuffled}
        order = ("sequential", "random") if trial % 2 == 0 else ("random", "sequential")
        for mode in order:
            times = []
            with (Path(root) / DATA_FILE).open("rb") as f:
                start = time.perf_counter()
                for index in indices[mode]:
                    t = time.perf_counter()
                    f.seek(index * RECORD_BYTES)
                    payload = f.read(RECORD_BYTES)
                    times.append((time.perf_counter() - t) * 1000)
                    if len(payload) != RECORD_BYTES:
                        raise OSError("Short dataset record")
                elapsed = time.perf_counter() - start
            rows.append({"repeat": trial + 1, "access": mode, "records": reads,
                         "bytes": reads * RECORD_BYTES, "elapsed_s": elapsed,
                         "read_mib_s": reads * RECORD_BYTES / (1024**2 * elapsed),
                         "p95_record_ms": percentile(times, 95)})
    aggregates = [{"access": mode,
                   "median_read_mib_s": median(r["read_mib_s"] for r in rows if r["access"] == mode),
                   "median_p95_record_ms": median(r["p95_record_ms"] for r in rows if r["access"] == mode)}
                  for mode in ("sequential", "random")]
    result = {"schema_version": 1, "dataset": manifest, "reads": reads, "repeats": repeats,
              "seed": seed, "cache_policy": "OS and Python buffered; cache not flushed",
              "scope": "same prefix records; not physical device bandwidth", "trials": rows,
              "aggregates": aggregates}
    folder = Path(output) / ("storage-" + uuid.uuid4().hex)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "storage.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (folder / "storage.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Buffered storage experiment", "", "Cache not flushed; these are application-level reads, not SSD bandwidth.",
             "", "| Access | Median MiB/s | Median P95 record ms |", "|---|---:|---:|"]
    for row in aggregates:
        lines.append(f"| {row['access']} | {row['median_read_mib_s']:.2f} | {row['median_p95_record_ms']:.4f} |")
    (folder / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return folder, result

