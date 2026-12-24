import json
from pathlib import Path
import tempfile
import time
import unittest
from tensorlab.jobs import JobManager
from tensorlab.prometheus import Exposition,MetricsCollector,add_result,add_host
from test_jobs import wait_for

class FakeSampler:
    def sample(self):
        return {"cpu_ratio":.25,"memory_total_bytes":1000,"memory_used_bytes":500,
                "gpus":[{"index":0,"name":'GPU "test"\\x',"utilization_pct":50,
                         "memory_used_mib":128,"memory_total_mib":4096,"temperature_c":45}]}

class MetricsTests(unittest.TestCase):
    def test_units_and_escaping(self):
        ex=Exposition()
        add_host(ex,FakeSampler().sample())
        text=ex.render()
        self.assertIn("tensorlab_host_cpu_utilization_ratio 0.25",text)
        self.assertIn("134217728",text)
        self.assertIn('name="GPU \\"test\\"\\\\x"',text)
        ex.add("absent","Absent",None)
        ex.add("absent","Absent",float("nan"))
        self.assertNotIn("absent",ex.render())
        with self.assertRaises(ValueError):
            ex.add("tensorlab_host_cpu_utilization_ratio","duplicate",.3)

    def test_result_metrics_units(self):
        ex=Exposition()
        add_result(ex,"benchmark",{"device":"cpu","precision":"fp32","config":{"workload":"training"},
            "summary":{"throughput_samples_s":100,"p95_batch_latency_ms":40}})
        add_result(ex,"inference",{"backend":"mock","device":"simulation","config":{"precision":"fp32"},
            "summary":{"completed_rps":200,"p95_latency_ms":20,"rejection_pct":25}})
        add_result(ex,"precision",{"candidate":"amp-fp16","workload":"training","requested_device":"cuda",
            "aggregates":[{"batch_size":16,"throughput_speedup":1.5,"memory_savings_pct":10}]})
        add_result(ex,"storage",{"aggregates":[{"access":"random","median_read_mib_s":2}]})
        add_result(ex,"pipeline",{"device":"cpu","config":{"workload":"training","source":"ram"},
            "summary":{"mean_load_ms":5,"throughput_samples_s":50}})
        text=ex.render()
        self.assertIn('tensorlab_latest_batch_latency_seconds{device="cpu",kind="benchmark",percentile="p95",precision="fp32",source="resident",workload="training"} 0.04',text)
        self.assertIn('tensorlab_latest_requests_per_second{backend="mock",device="simulation",precision="fp32"} 200',text)
        self.assertIn('tensorlab_latest_inference_rejection_ratio{backend="mock",device="simulation",precision="fp32"} 0.25',text)
        self.assertIn('tensorlab_latest_storage_read_bytes_per_second{access="random"} 2097152',text)
        self.assertIn('tensorlab_latest_precision_memory_savings_ratio',text)
        self.assertIn('tensorlab_latest_pipeline_phase_seconds',text)

    def test_real_jobs_and_metrics_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager=JobManager(tmp,timeout_s=30)
            manager.start()
            try:
                first=manager.submit("storage",{"records":64,"reads":32,"repeats":1})
                second=manager.submit("inference",{"backend":"mock","requests":12,"warmup":0})
                for job in (first,second):
                    self.assertEqual(wait_for(manager,job["id"])["status"],"succeeded")
                collector=MetricsCollector(manager,sampler=FakeSampler())
                text=collector.collect_once()
                self.assertIn('tensorlab_jobs{kind="storage",status="succeeded"} 1',text)
                self.assertIn('tensorlab_latest_result_available{backend="mock",kind="inference"} 1',text)
                self.assertIn('tensorlab_latest_requests_per_second{backend="mock"',text)
                self.assertIn('tensorlab_latest_storage_read_bytes_per_second',text)
                self.assertNotIn('backend="torch",device="simulation"',text)
                self.assertEqual(len(collector.cache),2)
                collector.collect_once()
                self.assertEqual(len(collector.cache),2)
            finally: manager.stop()

    def test_collector_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager=JobManager(tmp)
            collector=MetricsCollector(manager,interval=.2,sampler=FakeSampler())
            collector.start()
            try:
                deadline=time.monotonic()+3
                while "tensorlab_exporter_collection_success 1" not in collector.render() and time.monotonic()<deadline:
                    time.sleep(.02)
                self.assertIn("tensorlab_exporter_collection_success 1",collector.render())
            finally: collector.stop()
            self.assertFalse(collector.thread.is_alive())

    def test_dashboard_queries_and_layout(self):
        dashboard=json.loads(Path("monitoring/grafana/dashboards/tensorlab.json").read_text(encoding="utf-8"))
        ids=set()
        cells=set()
        for panel in dashboard["panels"]:
            self.assertNotIn(panel["id"],ids)
            ids.add(panel["id"])
            pos=panel["gridPos"]
            self.assertLessEqual(pos["x"]+pos["w"],24)
            for x in range(pos["x"],pos["x"]+pos["w"]):
                for y in range(pos["y"],pos["y"]+pos["h"]):
                    self.assertNotIn((x,y),cells)
                    cells.add((x,y))
            for target in panel["targets"]:
                self.assertEqual(target["datasource"]["uid"],"tensorlab-prometheus")
                self.assertTrue(target["expr"])
        self.assertEqual(len(ids),20)

