import json
import tempfile
import unittest
from tensorlab.compare import compare, paired_metrics
from tensorlab.config import BenchmarkConfig
from tensorlab.workload import resolve_device

def fake_result(config, run_id, valid=True):
    amp = config.precision != "fp32"
    return {"run_id": str(run_id), "precision": config.precision, "device": config.device,
            "config": {"workload": config.workload, "batch_size": config.batch_size},
            "summary": {"throughput_samples_s": 200 if amp else 100,
                        "p95_batch_latency_ms": 10 if amp else 20,
                        "cuda_peak_allocated_bytes": 50 if amp else 100},
            "validation": {"valid_for_comparison": valid},
            "batch_latencies_ms": [10], "resource_samples": []}

class CompareTests(unittest.TestCase):
    def test_ratio_and_memory(self):
        base = BenchmarkConfig(device="cuda")
        from dataclasses import replace
        fp = fake_result(base, 1)
        amp = fake_result(replace(base, precision="amp-fp16"), 2)
        result = paired_metrics(fp, amp)
        self.assertEqual(result["throughput_speedup"], 2)
        self.assertEqual(result["p95_latency_speedup"], 2)
        self.assertEqual(result["memory_savings_pct"], 50)
        amp["summary"]["cuda_peak_allocated_bytes"] = None
        self.assertIsNone(paired_metrics(fp, amp)["memory_savings_pct"])

    def test_sweep_alternation_and_export(self):
        seen = []
        def runner(cfg):
            seen.append((cfg.batch_size, cfg.precision))
            return fake_result(cfg, len(seen))
        with tempfile.TemporaryDirectory() as tmp:
            folder, result = compare(BenchmarkConfig(device="cuda"), [16, 32], 2, "amp-fp16", tmp, runner)
            self.assertEqual(seen[:4], [(16, "fp32"), (16, "amp-fp16"), (16, "amp-fp16"), (16, "fp32")])
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["aggregates"][0]["valid_pairs"], 2)
            self.assertEqual(result["aggregates"][0]["throughput_speedup"], 2)
            self.assertEqual(json.loads((folder / "comparison.json").read_text()), result)
            self.assertTrue((folder / "comparison.csv").is_file())
            self.assertTrue((folder / "report.md").is_file())

    def test_invalid_and_failed_runs_excluded(self):
        seen = []
        def runner(cfg):
            seen.append(cfg.precision)
            if len(seen) == 2:
                raise RuntimeError("out of memory")
            return fake_result(cfg, len(seen), valid=len(seen) != 3)
        with tempfile.TemporaryDirectory() as tmp:
            _, result = compare(BenchmarkConfig(device="cuda"), [16], 3, "amp-fp16", tmp, runner)
            self.assertEqual(result["status"], "partial")
            self.assertEqual(result["aggregates"][0]["valid_pairs"], 1)
            self.assertEqual([x["status"] for x in result["attempts"]], ["ok","failed","invalid","ok","ok","ok"])

    def test_no_valid_pairs(self):
        def runner(cfg):
            raise RuntimeError("unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            _, result = compare(BenchmarkConfig(device="cuda"), [16], 1, "amp-fp16", tmp, runner)
            self.assertEqual(result["status"], "failed")
            self.assertIsNone(result["aggregates"][0]["throughput_speedup"])

    def test_cpu_fp16_rejected(self):
        with self.assertRaises(ValueError):
            BenchmarkConfig(device="cpu", precision="amp-fp16")
        class FakeCuda:
            def is_available(self):
                return False
        class FakeTorch:
            cuda = FakeCuda()
        with self.assertRaises(RuntimeError):
            resolve_device(BenchmarkConfig(precision="amp-fp16"), FakeTorch())

    def test_invalid_experiment_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            for batches, repeats in [([0], 1), ([1, 1], 1), ([1], 0)]:
                with self.assertRaises(ValueError):
                    compare(BenchmarkConfig(), batches, repeats, "amp-bf16", tmp)

