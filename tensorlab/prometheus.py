"""Cached Prometheus exposition of live host and persistent job metrics.

No third-party collector dependency; absent/invalid metrics are omitted rather than zero-filled.
"""
from collections import OrderedDict
from datetime import datetime
import json
import logging
import math
import threading
import time
from .jobspec import KINDS
from .telemetry import HostSampler

LOG=logging.getLogger(__name__)
STATES=("queued","running","succeeded","failed","cancelled","interrupted")

def _label(value):
    return str(value).replace("\\","\\\\").replace("\n","\\n").replace('"','\\"')

class Exposition:
    def __init__(self):
        self.families=OrderedDict()

    def add(self,name,help_text,value,labels=None):
        if value is None or type(value) not in (int,float) or not math.isfinite(value):
            return
        family=self.families.setdefault(name,{"help":help_text,"samples":{}})
        key=tuple(sorted((str(k),str(v)) for k,v in (labels or {}).items()))
        if key in family["samples"]:
            raise ValueError("Duplicate sample for "+name)
        family["samples"][key]=value

    def render(self):
        lines=[]
        for name,data in self.families.items():
            lines.extend([f"# HELP {name} {data['help']}",f"# TYPE {name} gauge"])
            for labels,value in data["samples"].items():
                label_text="{"+",".join(k+'="'+_label(v)+'"' for k,v in labels)+"}" if labels else ""
                lines.append(f"{name}{label_text} {value}")
        return "\n".join(lines)+"\n"

def _seconds(value):
    return value/1000 if type(value) in (float,int) else None

def _scaled(value,factor):
    return value*factor if type(value) in (float,int) else None

def _timestamp(value):
    return datetime.fromisoformat(value).timestamp() if value else None

def add_host(ex,sample):
    ex.add("tensorlab_host_cpu_utilization_ratio","System CPU utilization fraction",sample.get("cpu_ratio"))
    ex.add("tensorlab_host_memory_total_bytes","System memory total bytes",sample.get("memory_total_bytes"))
    ex.add("tensorlab_host_memory_used_bytes","System memory total minus available bytes",sample.get("memory_used_bytes"))
    gpus=sample.get("gpus",[])
    ex.add("tensorlab_gpu_telemetry_available","One when visible GPU telemetry is available",int(bool(gpus)))
    for gpu in gpus:
        labels={"gpu":gpu["index"],"name":gpu["name"]}
        ex.add("tensorlab_gpu_utilization_ratio","Visible physical GPU utilization fraction",_scaled(gpu.get("utilization_pct"),.01),labels)
        ex.add("tensorlab_gpu_memory_used_bytes","Visible physical GPU memory used bytes",_scaled(gpu.get("memory_used_mib"),1024**2),labels)
        ex.add("tensorlab_gpu_memory_total_bytes","Visible physical GPU memory total bytes",_scaled(gpu.get("memory_total_mib"),1024**2),labels)
        ex.add("tensorlab_gpu_temperature_celsius","Visible physical GPU temperature Celsius",gpu.get("temperature_c"),labels)

def add_result(ex,kind,data):
    cfg=data.get("config",{})
    if kind in ("benchmark","pipeline"):
        summary=data["summary"]
        labels={"kind":kind,"workload":cfg["workload"],"device":data["device"],
                "precision":data.get("precision","fp32"),"source":cfg.get("source","resident")}
        ex.add("tensorlab_latest_samples_per_second","Latest completed batch workload throughput samples per second",
               summary.get("throughput_samples_s"),labels)
        for p in ("p50","p95","p99"):
            ex.add("tensorlab_latest_batch_latency_seconds","Latest completed batch latency percentile seconds",
                   _seconds(summary.get(p+"_batch_latency_ms")),{**labels,"percentile":p})
        ex.add("tensorlab_latest_cuda_peak_allocated_bytes","Latest completed PyTorch peak allocated bytes",
               summary.get("cuda_peak_allocated_bytes"),labels)
        if kind=="pipeline":
            for phase in ("load","transfer","compute"):
                ex.add("tensorlab_latest_pipeline_phase_seconds","Latest completed pipeline mean phase seconds",
                       _seconds(summary.get("mean_"+phase+"_ms")),{**labels,"phase":phase})
    elif kind=="inference":
        summary=data["summary"]
        labels={"backend":data["backend"],"device":data["device"],"precision":cfg["precision"]}
        ex.add("tensorlab_latest_requests_per_second","Latest completed inference throughput requests per second; mock is simulation",
               summary.get("completed_rps"),labels)
        for p in ("p50","p95","p99"):
            ex.add("tensorlab_latest_request_latency_seconds","Latest completed successful request latency seconds",
                   _seconds(summary.get(p+"_latency_ms")),{**labels,"percentile":p})
        for name,key in (("rejection","rejection_pct"),("failure","failure_pct"),("slo_success","slo_success_pct_all_attempts")):
            ex.add("tensorlab_latest_inference_"+name+"_ratio",
                   "Latest completed inference "+name+" fraction across attempts",_scaled(summary.get(key),.01),labels)
        ex.add("tensorlab_latest_inference_batch_size","Latest inference mean observed batch size",summary.get("mean_batch_size"),labels)
    elif kind=="storage":
        for row in data["aggregates"]:
            ex.add("tensorlab_latest_storage_read_bytes_per_second","Latest buffered application read bytes per second; not raw SSD",
                   _scaled(row.get("median_read_mib_s"),1024**2),{"access":row["access"]})
            ex.add("tensorlab_latest_storage_record_latency_seconds","Latest median p95 buffered record latency seconds",
                   _seconds(row.get("median_p95_record_ms")),{"access":row["access"]})
    elif kind=="precision":
        for row in data["aggregates"]:
            labels={"batch_size":row["batch_size"],"candidate":data["candidate"],
                    "workload":data["workload"],"device":data["requested_device"]}
            ex.add("tensorlab_latest_precision_throughput_speedup_ratio","Latest median paired AMP over FP32 throughput ratio",
                   row.get("throughput_speedup"),labels)
            ex.add("tensorlab_latest_precision_memory_savings_ratio","Latest median paired allocated memory savings fraction",
                   _scaled(row.get("memory_savings_pct"),.01),labels)

class MetricsCollector:
    def __init__(self,manager,interval=2.0,sampler=None):
        if not 0.2<=interval<=60:
            raise ValueError("Telemetry interval must be 0.2-60 seconds")
        self.manager=manager
        self.interval=interval
        self.sampler=sampler or HostSampler()
        self.cache={}
        self._text="# HELP tensorlab_exporter_collection_success Last collection success\n# TYPE tensorlab_exporter_collection_success gauge\ntensorlab_exporter_collection_success 0\n"
        self.stop_event=threading.Event()
        self.thread=None

    def _jobs(self,ex):
        with self.manager.store.connection() as db:
            counts={(r["kind"],r["status"]):r["n"] for r in db.execute(
                "SELECT kind,status,COUNT(*) AS n FROM jobs GROUP BY kind,status")}
            running=db.execute("SELECT started_at FROM jobs WHERE status='running' ORDER BY started_at LIMIT 1").fetchone()
            latest=[]
            for kind in KINDS:
                for backend in (("torch","mock") if kind=="inference" else (None,)):
                    q="SELECT * FROM jobs WHERE status='succeeded' AND kind=?"
                    args=[kind]
                    if backend:
                        # Query rows by kind, then filter bounded backend labels in Python.
                        cursor=db.execute(q+" ORDER BY finished_at DESC,id DESC",args)
                        row=next((r for r in cursor if json.loads(r["params"]).get("backend")==backend),None)
                        cursor.close()
                    else:
                        row=db.execute(q+" ORDER BY finished_at DESC,id DESC LIMIT 1",args).fetchone()
                    if row is not None:
                        latest.append((kind,backend or ("filesystem" if kind=="storage" else "torch"),dict(row)))
        for kind in KINDS:
            for status in STATES:
                ex.add("tensorlab_jobs","Persisted job count by current state",counts.get((kind,status),0),
                       {"kind":kind,"status":status})
        ex.add("tensorlab_job_capacity","Maximum active queued and running jobs",self.manager.capacity)
        ex.add("tensorlab_worker_running","One when job worker thread is alive",
               int(self.manager.thread is not None and self.manager.thread.is_alive()))
        ex.add("tensorlab_active_job_age_seconds","Age of oldest running job; zero when none",
               max(0,time.time()-_timestamp(running["started_at"])) if running else 0)
        filenames={"benchmark":"result.json","precision":"comparison.json","inference":"inference.json",
                   "storage":"storage.json","pipeline":"pipeline.json"}
        active_cache={}
        for kind,backend,row in latest:
            labels={"kind":kind,"backend":backend}
            timestamp=_timestamp(row["finished_at"])
            ex.add("tensorlab_latest_job_completed_timestamp_seconds","Latest successful job completion Unix timestamp",timestamp,labels)
            ex.add("tensorlab_latest_job_duration_seconds","Latest successful job wall duration seconds",
                   timestamp-_timestamp(row["started_at"]) if row["started_at"] else None,labels)
            id=row["id"]
            try:
                data=self.cache.get(id)
                if data is None:
                    root=self.manager.jobs_dir/id/"results"
                    paths=list(root.rglob(filenames[kind]))
                    if len(paths)!=1:
                        raise ValueError("Expected exactly one primary benchmark result")
                    path=paths[0].relative_to(self.manager.jobs_dir/id).as_posix()
                    verified=self.manager.artifact_path(id,path)
                    data=json.loads(verified.read_text(encoding="utf-8"))
                # Build into a temporary exposition to avoid partial families on malformed reports.
                temp=Exposition()
                add_result(temp,kind,data)
                for name,family in temp.families.items():
                    for samples,value in family["samples"].items():
                        ex.add(name,family["help"],value,dict(samples))
                active_cache[id]=data
                available=1
            except (OSError,ValueError,KeyError,TypeError) as exc:
                LOG.warning("Latest %s result unavailable: %s",kind,exc)
                available=0
            ex.add("tensorlab_latest_result_available","One when latest successful report can be read",available,labels)
        self.cache=active_cache

    def collect_once(self):
        ex=Exposition()
        add_host(ex,self.sampler.sample())
        self._jobs(ex)
        ex.add("tensorlab_exporter_collection_success","Last collection success",1)
        ex.add("tensorlab_exporter_sample_timestamp_seconds","Last collection Unix timestamp",time.time())
        self._text=ex.render()
        return self._text

    def render(self):
        return self._text

    def _loop(self):
        while not self.stop_event.is_set():
            try:
                self.collect_once()
            except Exception:
                LOG.exception("Metric collection failed")
                ex=Exposition()
                ex.add("tensorlab_exporter_collection_success","Last collection success",0)
                self._text=ex.render()
            self.stop_event.wait(self.interval)

    def start(self):
        if self.thread and self.thread.is_alive(): raise RuntimeError("Collector already running")
        self.stop_event.clear()
        self.thread=threading.Thread(target=self._loop,name="tensorlab-metrics",daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=10)
            if self.thread.is_alive(): raise RuntimeError("Metrics sampler did not stop")

