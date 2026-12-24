"""Repeatable benchmark suites, quality gates and comparable-run regression reports."""
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import time
from . import __version__
from .hardware import inspect_hardware
from .jobs import JobManager,TERMINAL
from .jobspec import normalize_spec

METRICS={
 "storage":{"sequential_mib_s":("higher","MiB/s"),"random_mib_s":("higher","MiB/s"),"random_p95_ms":("lower","ms")},
 "inference":{"completed_rps":("higher","requests/s"),"p95_latency_ms":("lower","ms"),
              "rejection_pct":("lower","percentage points"),"failure_pct":("lower","percentage points"),
              "slo_success_pct_all_attempts":("higher","percentage points")},
 "benchmark":{"throughput_samples_s":("higher","samples/s"),"p95_batch_latency_ms":("lower","ms"),
              "cuda_peak_allocated_bytes":("lower","bytes")},
 "pipeline":{"throughput_samples_s":("higher","samples/s"),"p95_batch_latency_ms":("lower","ms"),
             "mean_load_ms":("lower","ms"),"mean_compute_ms":("lower","ms")},
 "precision":{"min_throughput_speedup":("higher","ratio"),"median_throughput_speedup":("higher","ratio")}
}
FILES={"storage":"storage.json","inference":"inference.json","benchmark":"result.json",
       "pipeline":"pipeline.json","precision":"comparison.json"}

def finite(value):
    return type(value) in (int,float) and math.isfinite(value)

def canonical_hash(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def normalize_suite(spec):
    if not isinstance(spec,dict) or set(spec)-{"name","repeats","timeout_s","cases"}:
        raise ValueError("Unknown suite fields")
    name=spec.get("name")
    repeats=spec.get("repeats",3)
    timeout=spec.get("timeout_s",120)
    cases=spec.get("cases")
    if not isinstance(name,str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}",name):
        raise ValueError("Invalid suite name")
    if type(repeats) is not int or not 2<=repeats<=10 or type(timeout) is not int or not 5<=timeout<=7200:
        raise ValueError("repeats 2-10, timeout_s 5-7200 required")
    if not isinstance(cases,list) or not 1<=len(cases)<=20: raise ValueError("1-20 cases required")
    result=[]
    names=set()
    for case in cases:
        if not isinstance(case,dict) or set(case)!={"name","kind","parameters","metrics"}:
            raise ValueError("Each case requires name, kind, parameters, metrics")
        cname,kind=case["name"],case["kind"]
        if not isinstance(cname,str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}",cname) or cname in names:
            raise ValueError("Invalid or duplicate case name")
        names.add(cname)
        params=normalize_spec(kind,case["parameters"])
        if params.get("device")=="auto":
            raise ValueError("Suite cases must explicitly select cpu or cuda for reproducibility")
        policies={}
        if not isinstance(case["metrics"],dict) or not case["metrics"]: raise ValueError("Select metrics")
        for metric,policy in case["metrics"].items():
            if metric not in METRICS[kind] or not isinstance(policy,dict) or set(policy)-{
                    "max_regression_pct","absolute_tolerance","min","max"}:
                raise ValueError("Unknown metric or policy")
            clean={"max_regression_pct":policy.get("max_regression_pct",20),"absolute_tolerance":policy.get("absolute_tolerance",0)}
            for key in ("min","max"):
                if key in policy: clean[key]=policy[key]
            if any(not finite(v) for v in clean.values()) or any(clean[k]<0 for k in ("max_regression_pct","absolute_tolerance")):
                raise ValueError("Metric thresholds must be finite and tolerances nonnegative")
            if "min" in clean and "max" in clean and clean["min"]>clean["max"]: raise ValueError("Invalid min/max")
            policies[metric]=clean
        result.append({"name":cname,"kind":kind,"parameters":params,"metrics":policies})
    return {"name":name,"repeats":repeats,"timeout_s":timeout,"cases":result}

def fingerprint(machine_tag):
    h=inspect_hardware()
    return {"machine_tag":machine_tag,"os":h["os"],"python":h["python"],"cpu":h["cpu"],
            "logical_cpus":h["logical_cpus"],"ram_bytes":h["ram_bytes"],"torch":h["torch"],"gpu_driver_versions":h.get("gpu_driver_versions",[]),
            "gpus":[{"name":g["name"],"memory_total_mib":g.get("memory_total_mib")} for g in h["gpus"]]}

def extract(kind,data):
    if kind=="storage":
        rows={r["access"]:r for r in data["aggregates"]}
        return {"sequential_mib_s":rows["sequential"]["median_read_mib_s"],
                "random_mib_s":rows["random"]["median_read_mib_s"],
                "random_p95_ms":rows["random"]["median_p95_record_ms"]}
    if kind=="precision":
        rows=data["aggregates"]
        if data["status"]!="complete" or not rows or any(r["valid_pairs"]!=r["requested_pairs"] for r in rows):
            raise ValueError("Incomplete precision pairs")
        values=[r["throughput_speedup"] for r in rows]
        if not all(finite(v) for v in values): raise ValueError("Invalid speedup")
        return {"min_throughput_speedup":min(values),"median_throughput_speedup":median(values)}
    if kind=="inference" and data["summary"]["failed"]:
        raise ValueError("Inference service failures")
    if kind=="benchmark" and not data["validation"]["valid_for_comparison"]:
        raise ValueError("Invalid benchmark")
    if kind=="pipeline" and not data["valid"]:
        raise ValueError("Invalid pipeline")
    return {k:data["summary"].get(k) for k in METRICS[kind]}

def _read_result(manager,job):
    matches=[r["name"] for r in manager.artifacts(job["id"]) if Path(r["name"]).name==FILES[job["kind"]]]
    if len(matches)!=1: raise ValueError("Missing or ambiguous primary result artifact")
    return json.loads(manager.artifact_path(job["id"],matches[0]).read_text(encoding="utf-8"))

def _wait(manager,id,timeout):
    deadline=time.monotonic()+timeout+20
    while time.monotonic()<deadline:
        job=manager.store.get(id)
        if job["status"] in TERMINAL: return job
        time.sleep(.1)
    manager.store.cancel(id)
    raise RuntimeError("Suite job wait timed out")

def quality(case,values):
    errors=[]
    for name,policy in case["metrics"].items():
        value=values.get(name)
        if not finite(value):
            errors.append(f"{name}: missing or nonfinite")
        else:
            if "min" in policy and value<policy["min"]: errors.append(f"{name}: below minimum")
            if "max" in policy and value>policy["max"]: errors.append(f"{name}: above maximum")
    return errors

def run_suite(spec,output,machine_tag="local"):
    spec=normalize_suite(spec)
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    env=fingerprint(machine_tag)
    manager=JobManager(output/"state",capacity=2,timeout_s=spec["timeout_s"])
    attempts=[]
    manager.start()
    try:
        for trial in range(spec["repeats"]):
            order=spec["cases"] if trial%2==0 else list(reversed(spec["cases"]))
            for case in order:
                row={"case":case["name"],"trial":trial+1,"status":"failed","job_id":None,"metrics":{},"errors":[]}
                try:
                    job=manager.submit(case["kind"],case["parameters"])
                    row["job_id"]=job["id"]
                    job=_wait(manager,job["id"],spec["timeout_s"])
                    if job["status"]!="succeeded": raise RuntimeError(job.get("error") or job["status"])
                    raw=extract(case["kind"],_read_result(manager,job))
                    row["metrics"]={k:raw.get(k) if finite(raw.get(k)) else None for k in case["metrics"]}
                    row["errors"]=quality(case,row["metrics"])
                    row["status"]="passed" if not row["errors"] else "failed"
                except (RuntimeError,ValueError,OSError,KeyError) as exc:
                    row["errors"].append(str(exc)[:500])
                attempts.append(row)
    finally: manager.stop()
    aggregates=[]
    for case in spec["cases"]:
        for metric in case["metrics"]:
            values=[r["metrics"][metric] for r in attempts if r["case"]==case["name"] and r["status"]=="passed"]
            direction,unit=METRICS[case["kind"]][metric]
            aggregates.append({"case":case["name"],"metric":metric,"direction":direction,"unit":unit,
                               "valid_trials":len(values),"requested_trials":spec["repeats"],
                               "median":median(values) if values else None,
                               "min":min(values) if values else None,"max":max(values) if values else None})
    status="passed" if len(attempts)==len(spec["cases"])*spec["repeats"] and all(r["status"]=="passed" for r in attempts) else "failed"
    report={"schema_version":1,"status":status,"tensorlab_version":__version__,
            "created_utc":datetime.now(timezone.utc).isoformat(),"commit":os.getenv("GITHUB_SHA"),
            "spec":spec,"spec_sha256":canonical_hash(spec),"environment":env,
            "environment_sha256":canonical_hash(env),"trials":attempts,"aggregates":aggregates}
    save_reports(report,output,"suite")
    return report

def compare_reports(baseline,candidate):
    errors=[]
    for report in (baseline,candidate):
        if report.get("schema_version")!=1 or report.get("status")!="passed": errors.append("Suite failed or incompatible schema")
        if report.get("spec_sha256")!=canonical_hash(report.get("spec")): errors.append("Spec fingerprint mismatch")
        if report.get("environment_sha256")!=canonical_hash(report.get("environment")): errors.append("Environment fingerprint mismatch")
    if baseline.get("spec_sha256")!=candidate.get("spec_sha256"): errors.append("Suite configurations differ")
    if baseline.get("environment_sha256")!=candidate.get("environment_sha256"): errors.append("Environments differ")
    result={"schema_version":1,"status":"inconclusive","errors":errors,"aggregates":[]}
    if errors: return result
    spec=normalize_suite(baseline["spec"])
    expected={(c["name"],m):(c,p) for c in spec["cases"] for m,p in c["metrics"].items()}
    def index(report):
        rows=report["aggregates"]
        keyed={(r["case"],r["metric"]):r for r in rows}
        if len(keyed)!=len(rows) or set(keyed)!=set(expected): raise ValueError("Missing or duplicate aggregate")
        return keyed
    try: left,right=index(baseline),index(candidate)
    except (ValueError,KeyError,TypeError) as exc:
        result["errors"].append(str(exc));return result
    for key,(case,policy) in expected.items():
        a,b=left[key],right[key]
        direction,unit=METRICS[case["kind"]][key[1]]
        if any(r.get("valid_trials")!=spec["repeats"] or not finite(r.get("median")) or r.get("direction")!=direction for r in (a,b)):
            result["errors"].append("Incomplete aggregate: "+"/".join(key));continue
        av,bv=a["median"],b["median"]
        deterioration=(av-bv) if direction=="higher" else (bv-av)
        tolerance=max(abs(av)*policy["max_regression_pct"]/100,policy["absolute_tolerance"])
        result["aggregates"].append({"case":key[0],"metric":key[1],"unit":unit,"direction":direction,
            "baseline":av,"candidate":bv,"deterioration":deterioration,"tolerance":tolerance,
            "regression_pct":100*deterioration/abs(av) if av else None,
            "status":"regression" if deterioration>tolerance else "passed"})
    if not result["errors"]:
        result["status"]="regression" if any(r["status"]=="regression" for r in result["aggregates"]) else "passed"
    return result

def save_reports(data,output,stem):
    output=Path(output)
    (output/(stem+".json")).write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    rows=data["aggregates"]
    if rows:
        with (output/(stem+".csv")).open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=[f"# TensorLab {stem} report",f"Status: {data['status']}",""]
    if data.get("errors"): lines.extend("- "+e for e in data["errors"])
    if rows:
        columns=list(rows[0])
        lines+=["| "+" | ".join(columns)+" |","| "+" | ".join("---" for _ in columns)+" |"]
        def fmt(v): return "N/A" if v is None else f"{v:.4g}" if isinstance(v,float) else str(v)
        lines.extend("| "+" | ".join(fmt(row[k]) for k in columns)+" |" for row in rows)
    lines+=["","Medians are repeated local measurements; mock service and buffered file reads are not GPU performance."]
    (output/(stem+".md")).write_text("\n".join(lines)+"\n",encoding="utf-8")

def main(argv=None):
    p=argparse.ArgumentParser("tensorlab-suite")
    cmds=p.add_subparsers(dest="cmd",required=True)
    run=cmds.add_parser("run")
    run.add_argument("--spec",required=True)
    run.add_argument("--output",required=True)
    run.add_argument("--machine-tag",default="local")
    compare=cmds.add_parser("compare")
    compare.add_argument("--baseline",required=True)
    compare.add_argument("--candidate",required=True)
    compare.add_argument("--output",required=True)
    args=p.parse_args(argv)
    try:
        if args.cmd=="run":
            data=run_suite(json.loads(Path(args.spec).read_text(encoding="utf-8")),args.output,args.machine_tag)
        else:
            baseline=json.loads(Path(args.baseline).read_text(encoding="utf-8"))
            candidate=json.loads(Path(args.candidate).read_text(encoding="utf-8"))
            data=compare_reports(baseline,candidate)
            Path(args.output).mkdir(parents=True,exist_ok=False)
            save_reports(data,args.output,"regression")
        print(json.dumps({"status":data["status"],"aggregates":data["aggregates"]},indent=2))
        return 0 if data["status"]=="passed" else 3 if data["status"]=="inconclusive" else 2
    except (OSError,ValueError,KeyError,TypeError) as exc:
        p.error(str(exc))

if __name__=="__main__":
    raise SystemExit(main())

