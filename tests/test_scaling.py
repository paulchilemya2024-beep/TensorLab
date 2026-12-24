import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import uuid
from tensorlab.inference import InferenceConfig,run_inference
from tensorlab.scaling import evaluate,scale
from tensorlab.profiling import storage_profile,torch_profile
from tensorlab.dataset import create_dataset

def base():
    return InferenceConfig(backend="mock",device="cpu",clients=1,max_batch=2,warmup=0,slo_ms=100)

class ScalingTests(unittest.TestCase):
    def test_slo_gate(self):
        s={"failed":0,"rejection_pct":0,"slo_success_pct_all_attempts":99,"p95_scheduled_latency_ms":80}
        self.assertTrue(evaluate(s,95,1,100)["passed"])
        for key,val in (("failed",1),("rejection_pct",2),("slo_success_pct_all_attempts",90),("p95_scheduled_latency_ms",None)):
            self.assertFalse(evaluate({**s,key:val},95,1,100)["passed"])

    def test_grid_and_holdout(self):
        def runner(cfg):
            good=cfg.arrival_rate<=cfg.workers*200
            if cfg.workers==2 and cfg.arrival_rate==400 and cfg.requests>40:good=False
            result={"run_id":uuid.uuid4().hex,"summary":{"failed":0,"rejection_pct":0 if good else 10,
                "slo_success_pct_all_attempts":100 if good else 85,"p95_scheduled_latency_ms":5,
                "completed_rps":cfg.arrival_rate},"resource_samples":[],"requests":[],"batches":[]}
            return result
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/"scale"
            data=scale(base(),[100,200,400],[1,2],.1,.2,2,2,95,1,folder,runner)
            self.assertEqual(data["status"],"complete")
            self.assertEqual(data["capacities"][0]["confirmed_tested_rate_rps"],200)
            self.assertEqual(data["capacities"][1]["exploratory_rate_rps"],400)
            self.assertIsNone(data["capacities"][1]["confirmed_tested_rate_rps"])
            self.assertEqual(json.loads((folder/"scale.json").read_text()),data)
            self.assertTrue((folder/"grid.csv").is_file())
            self.assertTrue((folder/"capacity.csv").is_file())

    def test_real_mock_cpu_efficiency(self):
        cfg=InferenceConfig(backend="mock",device="cpu",requests=16,clients=4,max_batch=4,warmup=0)
        result=run_inference(cfg,collect_resources=False)
        s=result["summary"]
        self.assertEqual(s["completed"],16)
        self.assertGreaterEqual(s["process_cpu_seconds"],0)
        self.assertGreaterEqual(s["process_cpu_seconds_per_request"],0)
        self.assertGreater(s["worker_service_occupancy_pct"],0)
        self.assertLessEqual(s["worker_service_occupancy_pct"],100.1)

    def test_grid_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            for rates,workers in (([100,100],[1]),([0],[1]),([100],[0]),([100000],[1])):
                with self.assertRaises(ValueError):
                    scale(base(),rates,workers,1,2,1,1,95,1,Path(tmp)/"scale")

    def test_storage_profiler(self):
        with tempfile.TemporaryDirectory() as tmp:
            data=Path(tmp)/"data";create_dataset(data,64)
            output=Path(tmp)/"profile"
            result=storage_profile(data,64,"random",output)
            self.assertEqual(result["reads"],64)
            self.assertTrue((output/"storage.prof").is_file())
            self.assertTrue((output/"functions.csv").is_file())
            self.assertGreater(result["functions"],0)

@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch is not installed")
class TorchProfileTests(unittest.TestCase):
    def test_cpu_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"trace"
            result=torch_profile("cpu","inference",2,2,1,1,out)
            self.assertEqual(result["device"],"cpu")
            self.assertTrue((out/"operators.csv").is_file())
            self.assertTrue((out/"trace.json").is_file())

    def test_cuda_trace(self):
        import torch
        if not torch.cuda.is_available():self.skipTest("CUDA unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"trace"
            result=torch_profile("cuda","training",2,2,1,1,out)
            self.assertEqual(result["device"],"cuda")
            self.assertTrue((out/"trace.json").is_file())

