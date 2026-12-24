import csv
import json
import tempfile
import unittest
from pathlib import Path
from tensorlab.config import BenchmarkConfig
from tensorlab.hardware import parse_gpu_rows
from tensorlab.metrics import percentile, summarize
from tensorlab.report import export_result

class CoreTests(unittest.TestCase):
    def test_config_validation(self):
        for kwargs in ({"steps": 0}, {"batch_size": -1}, {"device": "tpu"}, {"sample_interval": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                BenchmarkConfig(**kwargs)

    def test_percentile(self):
        self.assertEqual(percentile([3, 1, 2], 50), 2)
        self.assertAlmostEqual(percentile([0, 100], 95), 95)

    def test_metrics(self):
        result = summarize([10, 20], 8, 0.04)
        self.assertEqual(result["samples"], 16)
        self.assertEqual(result["throughput_samples_s"], 400)

    def test_gpu_parser(self):
        rows = parse_gpu_rows("0, NVIDIA GTX 1650, 20, 512, 4096, [N/A]\ninvalid\n")
        self.assertEqual(rows[0]["memory_total_mib"], 4096)
        self.assertIsNone(rows[0]["temperature_c"])

    def test_export(self):
        result = {"run_id": "test-run", "device": "cpu", "precision": "fp32",
                  "config": {"workload": "inference", "batch_size": 1},
                  "summary": summarize([10], 1, .01), "batch_latencies_ms": [10],
                  "resource_samples": [{"elapsed_s": 1, "host_cpu_pct": 12,
                                        "host_ram_pct": 20, "gpus": []}]}
        with tempfile.TemporaryDirectory() as tmp:
            folder = export_result(result, tmp)
            self.assertEqual(json.loads((folder / "result.json").read_text()), result)
            for filename in ("summary.csv", "latencies.csv", "resources.csv"):
                with (folder / filename).open(newline="") as file:
                    self.assertEqual(len(list(csv.reader(file))), 2)
            with self.assertRaises(FileExistsError):
                export_result(result, tmp)

