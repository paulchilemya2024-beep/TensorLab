import importlib.util
import json
import pickle
from pathlib import Path
import tempfile
import unittest
from tensorlab.dataset import create_dataset, load_manifest, verify_dataset, RecordDataset, DATA_FILE
from tensorlab.storage import benchmark_storage
from tensorlab.pipeline import PipelineConfig, summarize_phases, sweep_pipeline, run_pipeline

class DatasetTests(unittest.TestCase):
    def test_cli_dispatch(self):
        import contextlib
        import io
        from tensorlab.cli import main
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp)/"data"
            self.assertEqual(main(["dataset","--path",str(root),"--records","16"]),0)
            self.assertEqual(main(["verify-dataset","--path",str(root)]),0)
            self.assertEqual(main(["storage","--dataset",str(root),"--reads","8","--repeats","1","--output",tmp]),0)
    def test_deterministic_and_record_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,b = Path(tmp)/"a",Path(tmp)/"b"
            ma=create_dataset(a,16,7)
            mb=create_dataset(b,16,7)
            self.assertEqual(ma["sha256"],mb["sha256"])
            self.assertEqual(verify_dataset(a)["records"],16)
            disk,ram=RecordDataset(a,"disk"),RecordDataset(a,"ram")
            restored=None
            try:
                self.assertEqual(disk.record(3),ram.record(3))
                restored=pickle.loads(pickle.dumps(disk))
                self.assertEqual(restored.record(3),ram.record(3))
                with self.assertRaises(IndexError): disk.record(16)
            finally:
                disk.close()
                ram.close()
                if restored: restored.close()
            with self.assertRaises(FileExistsError): create_dataset(a,16,7)

    def test_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"data"
            create_dataset(root,8)
            with (root/DATA_FILE).open("r+b") as f:
                byte=f.read(1)
                f.seek(0)
                f.write(bytes([byte[0]^255]))
            with self.assertRaises(ValueError): verify_dataset(root)
            with (root/DATA_FILE).open("ab") as f: f.write(b"x")
            with self.assertRaises(ValueError): load_manifest(root)

    def test_storage_real(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"data"
            create_dataset(root,32)
            folder,result=benchmark_storage(root,16,2,output=tmp)
            self.assertEqual([r["access"] for r in result["trials"]],
                             ["sequential","random","random","sequential"])
            self.assertTrue(all(r["read_mib_s"]>0 for r in result["trials"]))
            self.assertEqual(json.loads((folder/"storage.json").read_text()),result)
            with self.assertRaises(ValueError): benchmark_storage(root,33,output=tmp)

    def test_phase_math(self):
        rows=[dict(load_ms=3,transfer_ms=2,compute_ms=5,total_ms=10)]*2
        summary=summarize_phases(rows,4,.020,"cuda")
        self.assertEqual(summary["throughput_samples_s"],400)
        self.assertAlmostEqual(summary["load_share_pct"],30)

    def test_config_and_sweep(self):
        for kwargs in ({"workers":-1},{"prefetch":0},{"device":"cpu","pin_memory":True}):
            with self.assertRaises(ValueError): PipelineConfig(**kwargs)
        visited=[]
        def fake(root,cfg):
            visited.append(cfg)
            if len(visited)==2: raise RuntimeError("fake error")
            return {"run_id":str(len(visited)), "valid":True,"phases":[{"iteration":1}],
                    "summary":summarize_phases([dict(load_ms=3,transfer_ms=0,compute_ms=7,total_ms=10)],4,.01,"cpu")}
        with tempfile.TemporaryDirectory() as tmp:
            folder,data=sweep_pipeline(tmp,PipelineConfig(device="cpu"),["disk"],[0,2],[2,4],[False],2,tmp,fake)
            self.assertEqual(len(visited),6)
            self.assertEqual(data["status"],"partial")
            self.assertEqual(data["aggregates"][0]["prefetch"],None)
            self.assertEqual(data["aggregates"][1]["valid_trials"],1)
            self.assertTrue((folder/"sweep.csv").is_file())
            self.assertTrue((folder/"report.md").is_file())

@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class PipelineIntegration(unittest.TestCase):
    def test_cpu_sources_and_spawn(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"data"
            create_dataset(root,16)
            for source,workers in [("ram",0),("disk",0),("disk",1)]:
                with self.subTest(source=source,workers=workers):
                    result=run_pipeline(root,PipelineConfig(source=source,workers=workers,device="cpu",
                        batch_size=2,warmup=1,steps=2,threads=1))
                    self.assertTrue(result["valid"])
                    self.assertEqual(result["summary"]["samples"],4)
                    self.assertEqual(result["summary"]["mean_transfer_ms"],0)

    def test_cuda_pinned(self):
        import torch
        if not torch.cuda.is_available(): self.skipTest("CUDA unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"data"
            create_dataset(root,16)
            result=run_pipeline(root,PipelineConfig(device="cuda",pin_memory=True,workers=1,
                                workload="inference",batch_size=2,warmup=1,steps=2))
            self.assertTrue(result["valid"])
            self.assertGreater(result["summary"]["cuda_peak_allocated_bytes"],0)


