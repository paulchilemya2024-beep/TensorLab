"""Kubernetes executor: one Job per benchmark, shared PVC for reports."""
from dataclasses import dataclass
import json
import os
import re
import threading
import time
from .jobs import JobManager, LOG
from .jobspec import normalize_spec

ID=re.compile(r"^[a-f0-9]{32}$")
LABEL=re.compile(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$")

@dataclass(frozen=True)
class KubeSettings:
    namespace: str="tensorlab"
    pvc: str="tensorlab-state"
    cpu_image: str="tensorlab:1.0-cpu"
    gpu_image: str="tensorlab:1.0-cuda"
    poll_s: float=1.0

    def __post_init__(self):
        for value in (self.namespace,self.pvc):
            if len(value)>63 or not LABEL.fullmatch(value):
                raise ValueError("Invalid namespace or PVC name")
        if not self.cpu_image or not self.gpu_image or not .05<=self.poll_s<=30:
            raise ValueError("Invalid Kubernetes settings")

    @classmethod
    def from_env(cls):
        return cls(namespace=os.getenv("TENSORLAB_KUBE_NAMESPACE","tensorlab"),
                   pvc=os.getenv("TENSORLAB_KUBE_PVC","tensorlab-state"),
                   cpu_image=os.getenv("TENSORLAB_KUBE_CPU_IMAGE","tensorlab:1.0-cpu"),
                   gpu_image=os.getenv("TENSORLAB_KUBE_GPU_IMAGE","tensorlab:1.0-cuda"))

def kube_params(kind,params):
    normalized=normalize_spec(kind,params)
    if normalized.get("device")=="auto":
        normalized["device"]="cpu"
    return normalize_spec(kind,normalized)

def job_name(id):
    if not ID.fullmatch(id):
        raise ValueError("Invalid job ID")
    return "tensorlab-"+id

def build_job(kind,params,id,settings,timeout_s):
    name=job_name(id)
    params=kube_params(kind,params)
    gpu=params.get("device")=="cuda"
    if not 1<=timeout_s<=7200:
        raise ValueError("Invalid deadline")
    labels={"app.kubernetes.io/name":"tensorlab","app.kubernetes.io/component":"benchmark",
            "tensorlab-job-id":id}
    resources={"requests":{"cpu":"1","memory":"1Gi"},"limits":{"cpu":"2","memory":"4Gi"}}
    if gpu:
        resources["requests"]["nvidia.com/gpu"]=1
        resources["limits"]["nvidia.com/gpu"]=1
    env=[{"name":"PYTHONUNBUFFERED","value":"1"}]
    if gpu: env.append({"name":"NVIDIA_DRIVER_CAPABILITIES","value":"compute,utility"})
    return {"apiVersion":"batch/v1","kind":"Job",
            "metadata":{"name":name,"namespace":settings.namespace,"labels":labels},
            "spec":{"backoffLimit":0,"activeDeadlineSeconds":timeout_s,"ttlSecondsAfterFinished":3600,
                    "parallelism":1,"completions":1,
                    "template":{"metadata":{"labels":labels},"spec":{
                        "restartPolicy":"Never","automountServiceAccountToken":False,
                        "securityContext":{"runAsNonRoot":True,"runAsUser":10001,"runAsGroup":10001,
                                           "fsGroup":10001,"seccompProfile":{"type":"RuntimeDefault"}},
                        "containers":[{"name":"benchmark","image":settings.gpu_image if gpu else settings.cpu_image,
                                       "imagePullPolicy":"IfNotPresent",
                                       "command":["python","-B","-m","tensorlab.kube_worker"],
                                       "args":["--kind",kind,"--job-id",id,"--params-json",json.dumps(params,allow_nan=False)],
                                       "env":env,"resources":resources,
                                       "securityContext":{"allowPrivilegeEscalation":False,"capabilities":{"drop":["ALL"]}},
                                       "volumeMounts":[{"name":"state","mountPath":"/state"}]}],
                        "volumes":[{"name":"state","persistentVolumeClaim":{"claimName":settings.pvc}}]}}}}

def outcome(job):
    if job is None:
        return "missing",None
    for condition in job.get("status",{}).get("conditions",[]):
        if condition.get("status")=="True":
            if condition.get("type")=="Complete": return "succeeded",None
            if condition.get("type")=="Failed":
                return "failed",str(condition.get("message") or condition.get("reason") or "Kubernetes Job failed")[:500]
    return "running",None

class KubernetesClient:
    """Official client, loaded only when Kubernetes execution is selected."""
    def __init__(self,namespace):
        try:
            from kubernetes import client,config
        except ImportError as exc:
            raise RuntimeError("Install TensorLab with the kube extra") from exc
        config.load_incluster_config()
        self.api=client.BatchV1Api()
        self.namespace=namespace
        self.serialize=self.api.api_client.sanitize_for_serialization

    def create(self,body):
        return self.serialize(self.api.create_namespaced_job(self.namespace,body,_request_timeout=5))

    def get(self,name):
        try:
            return self.serialize(self.api.read_namespaced_job(name,self.namespace,_request_timeout=5))
        except Exception as exc:
            if getattr(exc,"status",None)==404: return None
            raise

    def delete(self,name,uid):
        try:
            self.api.delete_namespaced_job(name,self.namespace,
                body={"propagationPolicy":"Foreground","preconditions":{"uid":uid}},_request_timeout=5)
        except Exception as exc:
            if getattr(exc,"status",None)!=404: raise

class KubeJobManager(JobManager):
    def __init__(self,root,capacity=16,timeout_s=900,settings=None,client=None):
        super().__init__(root,capacity,timeout_s)
        self.settings=settings or KubeSettings.from_env()
        self.client=client if client is not None else KubernetesClient(self.settings.namespace)

    def submit(self,kind,params):
        return super().submit(kind,kube_params(kind,params))

    def _owned(self,id,job):
        if job is None: return
        meta=job.get("metadata",{})
        if (meta.get("labels",{}).get("tensorlab-job-id")!=id
            or meta.get("name")!=job_name(id)
            or meta.get("labels",{}).get("app.kubernetes.io/component")!="benchmark"
            or not meta.get("uid")):
            raise RuntimeError("Refusing to manage unowned Kubernetes Job")

    def _clean(self,id):
        name=job_name(id)
        job=self.client.get(name)
        if job is None: return
        self._owned(id,job)
        self.client.delete(name,job["metadata"]["uid"])
        end=time.monotonic()+8
        while time.monotonic()<end:
            remaining=self.client.get(name)
            if remaining is None: return
            self._owned(id,remaining)
            if remaining["metadata"]["uid"]!=job["metadata"]["uid"]:
                raise RuntimeError("Job replaced during cleanup")
            time.sleep(min(self.settings.poll_s,.25))
        raise RuntimeError("Kubernetes deletion not confirmed; deadline remains active")

    def start(self):
        if self.thread and self.thread.is_alive(): raise RuntimeError("Controller already started")
        self.lock.acquire()
        try:
            # Do not resubmit ambiguous jobs after controller restart. Delete only known IDs.
            for row in self.store.list(100,"running"):
                self._clean(row["id"])
            self.store.interrupt_running()
            self.stop_event.clear()
            self.thread=threading.Thread(target=self._loop,name="tensorlab-kube-worker",daemon=True)
            self.thread.start()
        except BaseException:
            self.lock.release()
            raise

    def stop(self):
        self.stop_event.set()
        self.wake.set()
        if self.thread:
            self.thread.join(timeout=40)
            if self.thread.is_alive(): raise RuntimeError("Kubernetes worker did not stop; state lock retained")
        self.lock.release()

    def _execute(self,job):
        id=job["id"]
        path=self.jobs_dir/id
        started=False
        try:
            path.mkdir(exist_ok=False)
            body=build_job(job["kind"],job["parameters"],id,self.settings,self.timeout_s)
            if self.stop_event.is_set() or self.store.get(id)["cancel_requested"]:
                self.store.finish(id,"interrupted" if self.stop_event.is_set() else "cancelled")
                return
            started=True
            self.client.create(body)
            deadline=time.monotonic()+self.timeout_s+15
            while True:
                if self.stop_event.is_set() or self.store.get(id)["cancel_requested"]:
                    self._clean(id)
                    self.store.finish(id,"interrupted" if self.stop_event.is_set() else "cancelled")
                    return
                remote=self.client.get(job_name(id))
                self._owned(id,remote)
                state,error=outcome(remote)
                if state=="succeeded":
                    # Worker creates completion marker after all commands and reports succeed.
                    marker=path/"worker-complete.json"
                    if not marker.is_file():
                        self.store.finish(id,"failed",error="Job completed but shared artifact marker is absent")
                    else:
                        data=json.loads(marker.read_text(encoding="utf-8"))
                        if data.get("job_id")!=id or data.get("exit_code")!=0:
                            self.store.finish(id,"failed",error="Invalid artifact marker")
                        else:
                            self.store.finish(id,"succeeded",0)
                    return
                if state=="failed":
                    self.store.finish(id,"failed",error=error)
                    return
                if state=="missing":
                    self.store.finish(id,"failed",error="Kubernetes Job disappeared")
                    return
                if time.monotonic()>=deadline:
                    self._clean(id)
                    self.store.finish(id,"failed",error="Kubernetes controller timeout")
                    return
                self.stop_event.wait(self.settings.poll_s)
        except Exception as exc:
            message=str(exc)[:500]
            if started:
                try: self._clean(id)
                except Exception as cleanup: message=(message+"; cleanup unconfirmed: "+str(cleanup))[:500]
            self.store.finish(id,"failed",error=message)
            LOG.exception("Kubernetes job execution failed")





