"""Local trusted-user FastAPI control plane."""
from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Any, Literal
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from . import __version__
from .hardware import inspect_hardware
from .jobs import JobManager, QueueLimit, JobConflict
from .jobspec import KINDS
from .prometheus import MetricsCollector

class SubmitJob(BaseModel):
    model_config=ConfigDict(extra="forbid")
    kind: Literal["benchmark","precision","inference","storage","pipeline"]
    parameters: dict[str,Any]=Field(default_factory=dict)

def create_app(root=None,capacity=None,timeout_s=None):
    executor=os.getenv("TENSORLAB_EXECUTOR","local")
    if executor=="kubernetes":
        from .kube import KubeJobManager
        manager_class=KubeJobManager
    elif executor=="local":
        manager_class=JobManager
    else:
        raise ValueError("Unknown executor")
    manager=manager_class(root or os.getenv("TENSORLAB_STATE_DIR","state"),
                       capacity if capacity is not None else int(os.getenv("TENSORLAB_QUEUE_CAPACITY","16")),
                       timeout_s if timeout_s is not None else int(os.getenv("TENSORLAB_JOB_TIMEOUT","900")))
    collector=MetricsCollector(manager,float(os.getenv("TENSORLAB_METRICS_INTERVAL","2")))
    @asynccontextmanager
    async def lifespan(app):
        manager.start()
        app.state.manager=manager
        try:
            collector.start()
            yield
        finally:
            try:
                collector.stop()
            finally:
                manager.stop()

    app=FastAPI(title="TensorLab Performance API",version=__version__,lifespan=lifespan,
        description="Local, single-controller benchmark jobs. No authentication; bind to trusted localhost only.")

    def job(id):
        found=manager.store.get(id)
        if found is None: raise HTTPException(404,"Job not found")
        return found

    @app.get("/health")
    def health():
        running=manager.thread is not None and manager.thread.is_alive()
        if not running: raise HTTPException(503,"Worker unavailable")
        return {"status":"ok","version":__version__,"worker":"running","executor":executor,"job_kinds":KINDS}

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(collector.render(), media_type="text/plain; version=0.0.4; charset=utf-8")

    @app.get("/hardware")
    def hardware():
        return inspect_hardware()

    @app.post("/jobs",status_code=202)
    def submit(body: SubmitJob):
        try: return manager.submit(body.kind,body.parameters)
        except ValueError as exc: raise HTTPException(422,str(exc)) from exc
        except QueueLimit as exc: raise HTTPException(429,str(exc)) from exc
        except JobConflict as exc: raise HTTPException(409,str(exc)) from exc

    @app.get("/jobs")
    def list_jobs(limit: int=Query(50,ge=1,le=100),
                  status: Literal["queued","running","succeeded","failed","cancelled","interrupted"]|None=None):
        return {"jobs":manager.store.list(limit,status)}

    @app.get("/jobs/{job_id}")
    def get_job(job_id:str):
        return job(job_id)

    @app.post("/jobs/{job_id}/cancel")
    def cancel(job_id:str):
        job(job_id)
        try: return manager.store.cancel(job_id)
        except JobConflict as exc: raise HTTPException(409,str(exc)) from exc

    @app.get("/jobs/{job_id}/artifacts")
    def artifacts(job_id:str):
        job(job_id)
        return {"artifacts":manager.artifacts(job_id)}

    @app.get("/jobs/{job_id}/artifacts/{name:path}")
    def download(job_id:str,name:str):
        try: path=manager.artifact_path(job_id,name)
        except FileNotFoundError as exc: raise HTTPException(404,"Artifact not found") from exc
        return FileResponse(path,filename=path.name)

    return app

# Uvicorn factory: uvicorn tensorlab.api:create_app --factory --host 127.0.0.1 --port 8000



