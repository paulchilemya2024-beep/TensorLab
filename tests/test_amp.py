import importlib.util
import unittest
from tensorlab.config import BenchmarkConfig
from tensorlab.workload import run_benchmark

@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class AMPTests(unittest.TestCase):
    def test_cpu_bf16(self):
        for workload in ("inference", "training"):
            with self.subTest(workload=workload):
                result = run_benchmark(BenchmarkConfig(device="cpu", precision="amp-bf16",
                    workload=workload, batch_size=2, warmup=1, steps=2, threads=1))
                self.assertTrue(result["validation"]["valid_for_comparison"])
                self.assertEqual(result["precision"], "amp-bf16")

    def test_cuda_fp16(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA is unavailable")
        for workload in ("inference", "training"):
            with self.subTest(workload=workload):
                result = run_benchmark(BenchmarkConfig(device="cuda", precision="amp-fp16",
                    workload=workload, batch_size=2, warmup=2, steps=3))
                self.assertTrue(result["validation"]["valid_for_comparison"])
                self.assertGreater(result["summary"]["cuda_peak_allocated_bytes"], 0)
                if workload == "training":
                    self.assertEqual(result["validation"]["optimizer_updates"], 3)

