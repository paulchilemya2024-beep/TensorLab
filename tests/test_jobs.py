import importlib.util
from pathlib import Path
import tempfile
import time
import unittest
from tensorlab.jobspec import normalize_spec,build_commands
from tensorlab.jobs import JobManager,JobStore,QueueLimit,JobConflict,TERMINAL

def wait_for(manager,id,states=TERMINAL,timeout=30):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        job=manager.store.get(id)
        if job["status"] in states: return job
        time.sleep(.05)
    raise AssertionError(f"Job {id} did not reach {states}: {manager.store.get(id)}")

class SpecTests(unittest.TestCase):
    def test_commands_allowlisted(self):
        for kind in ("benchmark","precision","inference","storage","pipeline"):
            commands=build_commands(kind,{},Path("job"))
            self.assertTrue(all(c[1:4]==["-B","-m","tensorlab"] for c in commands))
            self.assertEqual(len(commands),2 if kind in ("storage","pipeline") else 1)
        with self.assertRaises(ValueError): normalize_spec("benchmark",{"output":"../../outside"})
        with self.assertRaises(ValueError): normalize_spec("benchmark",{"steps":"; whoami"})
        with self.assertRaises(ValueError): normalize_spec("inference",{"requests":False})
        with self.assertRaises(ValueError): normalize_spec("storage",{"reads":9,"records":8})
        with self.assertRaises(ValueError): normalize_spec("precision",{"batch_sizes":[1,1]})
        with self.assertRaises(ValueError): normalize_spec("pipeline",{"records":4})
        self.assertEqual(normalize_spec("inference",{"arrival_rate":100})["clients"],1)

class StoreTests(unittest.TestCase):
    def test_queue_and_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            store=JobStore(Path(tmp)/"jobs.db")
            a=store.create("storage",{},2)
            b=store.create("storage",{},2)
            with self.assertRaises(QueueLimit): store.create("storage",{},2)
            self.assertEqual(store.claim()["id"],a["id"])
            self.assertEqual(store.cancel(b["id"])["status"],"cancelled")
            store.interrupt_running()
            self.assertEqual(store.get(a["id"])["status"],"interrupted")
            self.assertEqual(len(store.list()),2)
            with self.assertRaises(JobConflict): store.cancel(a["id"])

    def test_real_subprocesses(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager=JobManager(tmp,timeout_s=30)
            manager.start()
            try:
                a=manager.submit("storage",{"records":64,"reads":32,"repeats":1})
                b=manager.submit("inference",{"backend":"mock","requests":12,"warmup":0})
                for job in (a,b):
                    ended=wait_for(manager,job["id"])
                    self.assertEqual(ended["status"],"succeeded",ended)
                    files=manager.artifacts(job["id"])
                    self.assertTrue(any(f["name"]=="job.log" for f in files))
                    self.assertTrue(any(f["name"].endswith(".json") for f in files))
                    for f in files:
                        self.assertTrue(manager.artifact_path(job["id"],f["name"]).is_file())
                    for name in ("../jobs.sqlite3","dataset/manifest.json","C:/windows/test.json","results/../../jobs.sqlite3"):
                        with self.assertRaises(FileNotFoundError): manager.artifact_path(job["id"],name)
            finally: manager.stop()
            recovered=JobManager(tmp)
            self.assertEqual(len(recovered.store.list()),2)
            self.assertTrue(all(j["status"]=="succeeded" for j in recovered.store.list()))

    def test_running_cancel_and_exclusive_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager=JobManager(tmp,timeout_s=30)
            manager.start()
            try:
                second=JobManager(tmp)
                with self.assertRaises(RuntimeError): second.start()
                job=manager.submit("inference",{"backend":"mock","requests":1000,"mock_base_ms":100,"warmup":0})
                wait_for(manager,job["id"],("running",))
                manager.store.cancel(job["id"])
                self.assertEqual(wait_for(manager,job["id"])["status"],"cancelled")
            finally: manager.stop()

    def test_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager=JobManager(tmp,timeout_s=1)
            manager.start()
            try:
                job=manager.submit("inference",{"backend":"mock","requests":1000,"mock_base_ms":100,"warmup":0})
                completed=wait_for(manager,job["id"])
                self.assertEqual(completed["status"],"failed")
                self.assertEqual(completed["error"],"Job timeout")
            finally: manager.stop()

@unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("fastapi","httpx","pydantic")),
                     "FastAPI HTTP test dependencies unavailable")
class APITests(unittest.TestCase):
    def test_api(self):
        from fastapi.testclient import TestClient
        from tensorlab.api import create_app
        with tempfile.TemporaryDirectory() as tmp,TestClient(create_app(tmp,capacity=2)) as client:
            self.assertEqual(client.get("/health").status_code,200)
            self.assertIn("tensorlab_exporter_collection_success",client.get("/metrics").text)
            self.assertEqual(client.post("/jobs",json={"kind":"storage","parameters":{"output":"../bad"}}).status_code,422)
            self.assertEqual(client.get("/jobs/missing").status_code,404)
            response=client.post("/jobs",json={"kind":"storage","parameters":{"records":64,"reads":32,"repeats":1}})
            self.assertEqual(response.status_code,202)
            id=response.json()["id"]
            deadline=time.monotonic()+30
            while time.monotonic()<deadline:
                job=client.get(f"/jobs/{id}").json()
                if job["status"] in TERMINAL: break
                time.sleep(.05)
            self.assertEqual(job["status"],"succeeded")
            artifacts=client.get(f"/jobs/{id}/artifacts").json()["artifacts"]
            name=next(a["name"] for a in artifacts if a["name"].endswith("storage.json"))
            self.assertEqual(client.get(f"/jobs/{id}/artifacts/{name}").status_code,200)
            self.assertEqual(client.get(f"/jobs/{id}/artifacts/dataset/manifest.json").status_code,404)
            self.assertEqual(len(client.get("/jobs").json()["jobs"]),1)


