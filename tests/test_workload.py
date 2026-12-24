import importlib.util
import unittest
from tensorlab.config import BenchmarkConfig
from tensorlab.workload import run_benchmark

@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class WorkloadTests(unittest.TestCase):
    def test_cpu_inference_and_training(self):
        for workload in ("inference", "training"):
            with self.subTest(workload=workload):
                result = run_benchmark(BenchmarkConfig(workload=workload, device="cpu",
                                       batch_size=2, warmup=1, steps=2, threads=1))
                self.assertEqual(result["summary"]["samples"], 4)
                self.assertGreater(result["summary"]["throughput_samples_s"], 0)
                self.assertIsNone(result["summary"]["cuda_peak_allocated_bytes"])

    def test_cuda(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("No CUDA device available in PyTorch")
        result = run_benchmark(BenchmarkConfig(device="cuda", batch_size=2, warmup=1, steps=2))
        self.assertGreater(result["summary"]["cuda_peak_allocated_bytes"], 0)

