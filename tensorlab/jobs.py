"""Single-controller durable SQLite queue and isolated benchmark subprocesses."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path, PurePosixPath
import sqlite3
import subprocess
import threading
import time
import uuid
from .jobspec import normalize_spec, build_commands

LOG=logging.getLogger(__name__)
TERMINAL=("succeeded","failed","cancelled","interrupted")
ARTIFACT_SUFFIXES=(".json",".csv",".md",".log")

class QueueLimit(RuntimeError): pass
class JobConflict(RuntimeError): pass

def now():
    return datetime.now(timezone.utc).isoformat()

class JobStore:
    def __init__(self,path):
        self.path=Path(path)
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, kind TEXT NOT NULL, params TEXT NOT NULL,
                status TEXT NOT NULL, created_at TEXT NOT NULL, started_at TEXT,
                finished_at TEXT, exit_code INTEGER, error TEXT, cancel_requested INTEGER NOT NULL DEFAULT 0)""")

    @contextmanager
    def connection(self):
        db=sqlite3.connect(self.path,timeout=10)
        db.row_factory=sqlite3.Row
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def decode(row):
        if row is None: return None
        data=dict(row)
        data["parameters"]=json.loads(data.pop("params"))
        data["cancel_requested"]=bool(data["cancel_requested"])
        return data

    def create(self,kind,params,capacity):
        params=normalize_spec(kind,params)
        job_id=uuid.uuid4().hex
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            active=db.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0]
            if active>=capacity: raise QueueLimit("Active job limit reached")
            db.execute("INSERT INTO jobs (id,kind,params,status,created_at) VALUES (?,?,?,?,?)",
                       (job_id,kind,json.dumps(params,allow_nan=False),"queued",now()))
        return self.get(job_id)

    def get(self,job_id):
        with self.connection() as db:
            return self.decode(db.execute("SELECT * FROM jobs WHERE id=?",(job_id,)).fetchone())

    def list(self,limit=50,status=None):
        with self.connection() as db:
            if status is None:
                rows=db.execute("SELECT * FROM jobs ORDER BY created_at DESC,id DESC LIMIT ?",(limit,)).fetchall()
            else:
                rows=db.execute("SELECT * FROM jobs WHERE status=? ORDER BY created_at DESC,id DESC LIMIT ?",(status,limit)).fetchall()
        return [self.decode(row) for row in rows]

    def claim(self):
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT id FROM jobs WHERE status='queued' ORDER BY created_at,id LIMIT 1").fetchone()
            if row is None: return None
            db.execute("UPDATE jobs SET status='running',started_at=? WHERE id=?",(now(),row["id"]))
            return self.decode(db.execute("SELECT * FROM jobs WHERE id=?",(row["id"],)).fetchone())

    def finish(self,job_id,status,exit_code=None,error=None):
        if status not in TERMINAL: raise ValueError("Invalid terminal status")
        with self.connection() as db:
            db.execute("""UPDATE jobs SET status=CASE WHEN cancel_requested=1 THEN 'cancelled' ELSE ? END,
                          finished_at=?,exit_code=?,error=? WHERE id=? AND status='running'""",
                       (status,now(),exit_code,error,job_id))
        return self.get(job_id)

    def cancel(self,job_id):
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT status FROM jobs WHERE id=?",(job_id,)).fetchone()
            if row is None: return None
            if row["status"]=="queued":
                db.execute("UPDATE jobs SET status='cancelled',cancel_requested=1,finished_at=? WHERE id=?",(now(),job_id))
            elif row["status"]=="running":
                db.execute("UPDATE jobs SET cancel_requested=1 WHERE id=?",(job_id,))
            elif row["status"]!="cancelled":
                raise JobConflict("Job is already terminal")
        return self.get(job_id)

    def interrupt_running(self):
        with self.connection() as db:
            db.execute("UPDATE jobs SET status='interrupted',finished_at=?,error=? WHERE status='running'",
                       (now(),"Controller restarted; prior job outcome unknown"))

class StateLock:
    """Prevent multiple controller processes operating on the same state directory."""
    def __init__(self,path):
        self.path=path
        self.file=None

    def acquire(self):
        self.file=open(self.path,"a+b")
        try:
            if os.name=="nt":
                import msvcrt
                self.file.seek(0,os.SEEK_END)
                if self.file.tell()==0:
                    self.file.write(b"0")
                    self.file.flush()
                self.file.seek(0)
                msvcrt.locking(self.file.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.file.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            self.file.close()
            self.file=None
            raise RuntimeError("Another controller holds the state lock") from exc

    def release(self):
        if self.file is not None:
            self.file.close()
            self.file=None

class JobManager:
    def __init__(self,root,capacity=16,timeout_s=900):
        if not 1<=capacity<=100 or not 1<=timeout_s<=7200:
            raise ValueError("Invalid queue or timeout")
        self.root=Path(root).resolve()
        self.root.mkdir(parents=True,exist_ok=True)
        self.jobs_dir=self.root/"jobs"
        self.jobs_dir.mkdir(exist_ok=True)
        self.store=JobStore(self.root/"jobs.sqlite3")
        self.capacity=capacity
        self.timeout_s=timeout_s
        self.lock=StateLock(self.root/"controller.lock")
        self.stop_event=threading.Event()
        self.wake=threading.Event()
        self.thread=None

    def start(self):
        if self.thread and self.thread.is_alive(): raise RuntimeError("Controller already started")
        self.lock.acquire()
        try:
            self.store.interrupt_running()
            self.stop_event.clear()
            self.thread=threading.Thread(target=self._loop,name="tensorlab-job-worker",daemon=True)
            self.thread.start()
        except BaseException:
            self.lock.release()
            raise

    def stop(self):
        self.stop_event.set()
        self.wake.set()
        if self.thread:
            self.thread.join(timeout=15)
            if self.thread.is_alive():
                raise RuntimeError("Worker did not stop; state lock retained")
        self.lock.release()

    def submit(self,kind,params):
        if self.stop_event.is_set(): raise JobConflict("Controller stopping")
        job=self.store.create(kind,params,self.capacity)
        self.wake.set()
        return job

    def _loop(self):
        while not self.stop_event.is_set():
            try:
                job=self.store.claim()
                if job is not None:
                    self._execute(job)
                    continue
            except Exception:
                LOG.exception("Job worker error")
            self.wake.wait(.2)
            self.wake.clear()

    def _terminate(self,proc):
        if proc.poll() is None:
            # Best-effort process-tree cleanup for DataLoader subprocesses.
            try:
                import psutil
                parent=psutil.Process(proc.pid)
                children=parent.children(recursive=True)
                for child in children:
                    try: child.terminate()
                    except psutil.Error: pass
                proc.terminate()
                _,alive=psutil.wait_procs(children,timeout=2)
                for child in alive:
                    try: child.kill()
                    except psutil.Error: pass
            except (ImportError,OSError):
                proc.terminate()
            except Exception:
                if proc.poll() is None: proc.terminate()
            try: proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3)

    def _execute(self,job):
        id=job["id"]
        directory=self.jobs_dir/id
        proc=None
        deadline=time.monotonic()+self.timeout_s
        try:
            directory.mkdir(exist_ok=False)
            commands=build_commands(job["kind"],job["parameters"],directory)
            with (directory/"job.log").open("w",encoding="utf-8") as log:
                for index,command in enumerate(commands,1):
                    if self.stop_event.is_set():
                        self.store.finish(id,"interrupted",error="Controller stopping"); return
                    if self.store.get(id)["cancel_requested"]:
                        self.store.finish(id,"cancelled",error="Cancelled"); return
                    log.write(f"Step {index}/{len(commands)}: {command[4]}\n")
                    log.flush()
                    env={**os.environ,"PYTHONUNBUFFERED":"1","PYTHONUTF8":"1"}
                    proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,
                                          shell=False,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                    while proc.poll() is None:
                        if self.stop_event.is_set():
                            self._terminate(proc)
                            self.store.finish(id,"interrupted",proc.returncode,"Controller stopping"); return
                        if self.store.get(id)["cancel_requested"]:
                            self._terminate(proc)
                            self.store.finish(id,"cancelled",proc.returncode,"Cancelled"); return
                        if time.monotonic()>=deadline:
                            self._terminate(proc)
                            self.store.finish(id,"failed",proc.returncode,"Job timeout"); return
                        time.sleep(.1)
                    if proc.returncode!=0:
                        self.store.finish(id,"failed",proc.returncode,"Benchmark command failed; see job.log"); return
                self.store.finish(id,"succeeded",0)
        except Exception as exc:
            if proc is not None and proc.poll() is None:
                self._terminate(proc)
            self.store.finish(id,"failed",error=str(exc)[:500])
            LOG.exception("Job execution failed")

    def artifact_path(self,id,name):
        if self.store.get(id) is None: raise FileNotFoundError("Unknown job")
        # Reject Windows path syntax, absolute paths, traversal and non-report files.
        if not name or "\\" in name or ":" in name:
            raise FileNotFoundError("Invalid artifact")
        relative=PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or relative.suffix.lower() not in ARTIFACT_SUFFIXES:
            raise FileNotFoundError("Invalid artifact")
        root=(self.jobs_dir/id).resolve()
        path=(root/Path(*relative.parts)).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise FileNotFoundError("Artifact not found")
        # Generated datasets are internal; only results and top-level log are public.
        if relative.as_posix()!="job.log" and relative.parts[0]!="results":
            raise FileNotFoundError("Artifact not public")
        return path

    def artifacts(self,id):
        if self.store.get(id) is None: return None
        root=self.jobs_dir/id
        candidates=[root/"job.log",*(root/"results").rglob("*")]
        rows=[]
        for path in candidates:
            if not path.is_file(): continue
            name=path.relative_to(root).as_posix()
            try:
                verified=self.artifact_path(id,name)
                rows.append({"name":name,"bytes":verified.stat().st_size})
            except FileNotFoundError: pass
        return sorted(rows,key=lambda x:x["name"])

