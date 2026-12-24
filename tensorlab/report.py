import csv
import json
from pathlib import Path

def export_result(result, output):
    folder = Path(output) / result["run_id"]
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        row = {"run_id": result["run_id"], "device": result["device"],
               "workload": result["config"]["workload"], "precision": result["precision"],
               "batch_size": result["config"]["batch_size"], **result["summary"],
               **result.get("validation", {})}
        writer = csv.DictWriter(file, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    with (folder / "latencies.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["iteration", "batch_latency_ms"])
        writer.writerows(enumerate(result["batch_latencies_ms"], start=1))
    with (folder / "resources.csv").open("w", newline="", encoding="utf-8") as file:
        columns = ["elapsed_s", "host_cpu_pct", "host_ram_pct", "gpu_index", "gpu_name",
                   "gpu_utilization_pct", "gpu_memory_used_mib", "gpu_memory_total_mib", "gpu_temperature_c"]
        writer = csv.writer(file)
        writer.writerow(columns)
        for sample in result["resource_samples"]:
            prefix = [sample["elapsed_s"], sample["host_cpu_pct"], sample["host_ram_pct"]]
            for gpu in sample["gpus"] or [{}]:
                writer.writerow(prefix + [gpu.get(k) for k in ("index", "name", "utilization_pct",
                               "memory_used_mib", "memory_total_mib", "temperature_c")])
    return folder


