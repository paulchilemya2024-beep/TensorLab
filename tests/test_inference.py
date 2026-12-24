import contextlib
import importlib.util
import io
import json
import tempfile
import time
import unittest
from dataclasses import replace
from tensorlab.inference import InferenceConfig,run_inference,export_inference,sweep_inference,summarize_requests
from tensorlab.cli import main

class InferenceTests(unittest.TestCase):
    def build(self,**kwargs):
        return replace(InferenceConfig(backend="mock",requests=32,clients=8,max_batch=4,
            queue_capacity=16,warmup=0,mock_base_ms=1,mock_item_ms=.25),**kwargs)

    def test_accounting_and_dynamic_batching(self):
        cfg=self.build(requests=48,workers=2)
        result=run_inference(cfg,collect_resources=False)
        s=result["summary"]
        self.assertEqual(s["attempted"],48)
        self.assertEqual(s["completed"],48)
        self.assertEqual(s["failed"]+s["rejected"],0)
        self.assertEqual(sum(b["size"] for b in result["batches"]),48)
        self.assertLessEqual(s["max_observed_batch"],4)
        self.assertGreater(s["max_observed_batch"],1)
        self.assertGreater(s["completed_rps"],0)
        self.assertLessEqual(s["p50_latency_ms"],s["p95_latency_ms"])
        self.assertLessEqual(s["p95_latency_ms"],s["p99_latency_ms"])

    def test_open_loop_overload(self):
        cfg=self.build(requests=80,clients=1,arrival_rate=5000,workers=1,
                       queue_capacity=1,max_batch=1,mock_base_ms=15)
        result=run_inference(cfg,collect_resources=False)
        s=result["summary"]
        self.assertEqual(s["attempted"],s["completed"]+s["rejected"]+s["failed"])
        self.assertGreater(s["rejected"],0)
        self.assertLess(s["slo_success_pct_all_attempts"],100)
        self.assertIsNotNone(s["p95_arrival_lag_ms"])

    def test_service_failure(self):
        class Failing:
            def execute(self,count):
                raise RuntimeError("controlled failure")
        cfg=self.build(requests=8,workers=1)
        result=run_inference(cfg,[Failing()],collect_resources=False)
        self.assertEqual(result["summary"]["failed"],8)
        self.assertIsNone(result["summary"]["p95_latency_ms"])
        self.assertEqual(result["summary"]["completed_rps"],0)

    def test_timeout_and_validation(self):
        for kwargs in ({"workers":0},{"queue_capacity":0},{"arrival_rate":float("nan")},
                       {"device":"cuda"},{"precision":"amp-fp16"},{"clients":2,"arrival_rate":10}):
            with self.assertRaises(ValueError):
                self.build(**kwargs)

    def test_export_and_sweep(self):
        cfg=self.build(requests=12,clients=2)
        def runner(conf):
            return run_inference(conf,collect_resources=False)
        with tempfile.TemporaryDirectory() as tmp:
            r=runner(cfg)
            path=export_inference(r,tmp)
            self.assertEqual(json.loads((path/"inference.json").read_text()),r)
            self.assertTrue((path/"requests.csv").is_file())
            self.assertTrue((path/"batches.csv").is_file())
            folder,data=sweep_inference(cfg,[1,2],[1],[1,2],[],1,tmp,runner)
            self.assertEqual(len(data["aggregates"]),4)
            self.assertEqual(data["status"],"complete")
            self.assertTrue((folder/"report.md").is_file())

    def test_cli_mock(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["infer","--backend","mock","--requests","8","--warmup","0",
                                   "--output",tmp]),0)

@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch is not installed")
class InferenceIntegration(unittest.TestCase):
    def test_torch_cpu(self):
        result=run_inference(InferenceConfig(backend="torch",device="cpu",requests=12,
            clients=4,workers=2,max_batch=4,warmup=1,threads=1),collect_resources=False)
        self.assertEqual(result["summary"]["completed"],12)
        self.assertEqual(result["backend"],"torch")

    def test_torch_cuda(self):
        import torch
        if not torch.cuda.is_available(): self.skipTest("CUDA unavailable")
        result=run_inference(InferenceConfig(backend="torch",device="cuda",requests=12,
            clients=4,workers=2,max_batch=4,warmup=1),collect_resources=False)
        self.assertEqual(result["summary"]["completed"],12)
        self.assertGreater(result["summary"]["cuda_peak_allocated_bytes"],0)

