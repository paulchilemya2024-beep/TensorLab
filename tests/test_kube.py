import copy
import json
from pathlib import Path
import tempfile
import threading
import unittest
from tensorlab.kube import KubeSettings,build_job,job_name,outcome,KubeJobManager
from tensorlab.kube_worker import run_worker
from test_jobs import wait_for

class FakeClient:
    def __init__(self,state,mode="complete"):
        self.state=state
        self.mode=mode
        self.jobs={}
        self.created=threading.Event()
        self.deleted=[]
    def create(self,body):
        job=copy.deepcopy(body)
        name=job["metadata"]["name"]
        job["metadata"]["uid"]="fake-"+name
        args=job["spec"]["template"]["spec"]["containers"][0]["args"]
        id=args[3]
        self.jobs[name]=job
        if self.mode=="complete":
            code=run_worker(args[1],json.loads(args[5]),id,self.state)
            job["status"]={"conditions":[{"status":"True","type":"Complete" if code==0 else "Failed"}]}
        elif self.mode=="no-marker":
            job["status"]={"conditions":[{"status":"True","type":"Complete"}]}
        elif self.mode=="failed":
            job["status"]={"conditions":[{"status":"True","type":"Failed","reason":"DeadlineExceeded"}]}
        self.created.set()
        return job
    def get(self,name):
        return self.jobs.get(name)
    def delete(self,name,uid):
        if self.jobs[name]["metadata"]["uid"]!=uid:
            raise RuntimeError("UID mismatch")
        self.deleted.append(name)
        self.jobs.pop(name)

class KubernetesTests(unittest.TestCase):
    def settings(self):
        return KubeSettings(poll_s=.05)

    def test_manifest_cpu_gpu_and_validation(self):
        id="a"*32
        cpu=build_job("inference",{"backend":"mock"},id,self.settings(),30)
        gpu=build_job("benchmark",{"device":"cuda","workload":"training"},id,self.settings(),30)
        c=cpu["spec"]["template"]["spec"]
        g=gpu["spec"]["template"]["spec"]
        self.assertEqual(cpu["spec"]["activeDeadlineSeconds"],30)
        self.assertFalse(c["automountServiceAccountToken"])
        self.assertNotIn("nvidia.com/gpu",c["containers"][0]["resources"]["limits"])
        self.assertEqual(g["containers"][0]["resources"]["limits"]["nvidia.com/gpu"],1)
        self.assertEqual(g["containers"][0]["resources"]["requests"]["nvidia.com/gpu"],1)
        self.assertEqual(c["volumes"][0]["persistentVolumeClaim"]["claimName"],"tensorlab-state")
        self.assertEqual(json.loads(c["containers"][0]["args"][5])["device"],"cpu")
        with self.assertRaises(ValueError): build_job("benchmark",{"output":"bad"},id,self.settings(),30)
        with self.assertRaises(ValueError): build_job("benchmark",{},"../bad",self.settings(),30)
        with self.assertRaises(ValueError): build_job("precision",{},id,self.settings(),30)

    def test_real_worker_artifacts_with_mock_cluster(self):
        with tempfile.TemporaryDirectory() as tmp:
            client=FakeClient(tmp)
            manager=KubeJobManager(tmp,timeout_s=30,settings=self.settings(),client=client)
            manager.start()
            try:
                job=manager.submit("storage",{"records":32,"reads":16,"repeats":1})
                result=wait_for(manager,job["id"])
                self.assertEqual(result["status"],"succeeded",result)
                self.assertTrue(any(a["name"].endswith("storage.json") for a in manager.artifacts(job["id"])))
                job=manager.submit("inference",{"backend":"mock","requests":12,"warmup":0})
                self.assertEqual(wait_for(manager,job["id"])["status"],"succeeded")
                self.assertTrue(any(a["name"].endswith("inference.json") for a in manager.artifacts(job["id"])))
            finally: manager.stop()

    def test_failure_and_missing_marker(self):
        for mode in ("failed","no-marker"):
            with tempfile.TemporaryDirectory() as tmp:
                manager=KubeJobManager(tmp,timeout_s=30,settings=self.settings(),client=FakeClient(tmp,mode))
                manager.start()
                try:
                    job=manager.submit("storage",{})
                    self.assertEqual(wait_for(manager,job["id"])["status"],"failed")
                finally: manager.stop()

    def test_cancel_and_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            client=FakeClient(tmp,"pending")
            manager=KubeJobManager(tmp,timeout_s=30,settings=self.settings(),client=client)
            manager.start()
            try:
                job=manager.submit("storage",{})
                self.assertTrue(client.created.wait(5))
                manager.store.cancel(job["id"])
                self.assertEqual(wait_for(manager,job["id"])["status"],"cancelled")
                self.assertIn(job_name(job["id"]),client.deleted)
            finally: manager.stop()
            old=manager.store.create("storage",{},16)
            manager.store.claim()
            client.create(build_job("storage",{},old["id"],self.settings(),30))
            recovered=KubeJobManager(tmp,settings=self.settings(),client=client)
            recovered.start()
            try:
                self.assertEqual(recovered.store.get(old["id"])["status"],"interrupted")
                self.assertIn(job_name(old["id"]),client.deleted)
            finally: recovered.stop()

    def test_refuse_unowned_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            client=FakeClient(tmp,"pending")
            manager=KubeJobManager(tmp,settings=self.settings(),client=client)
            id="b"*32
            client.create(build_job("storage",{},id,self.settings(),30))
            client.jobs[job_name(id)]["metadata"]["labels"]["tensorlab-job-id"]="wrong"
            with self.assertRaises(RuntimeError): manager._clean(id)
            self.assertIn(job_name(id),client.jobs)

