"""Strict, allowlisted API job schemas and CLI command construction."""
from dataclasses import asdict
import math
from pathlib import Path
import sys
from .config import BenchmarkConfig
from .inference import InferenceConfig
from .pipeline import PipelineConfig

KINDS=("benchmark","precision","inference","storage","pipeline")

DEFAULTS={
    "benchmark":asdict(BenchmarkConfig()),
    "precision":{**{k:v for k,v in asdict(BenchmarkConfig()).items() if k not in ("batch_size","precision")},
                 "batch_sizes":[16,32],"repeats":2,"amp_precision":"amp-fp16"},
    "inference":asdict(InferenceConfig()),
    "storage":{"records":8192,"reads":2048,"repeats":3,"seed":42},
    "pipeline":{**asdict(PipelineConfig()),"records":8192}
}

def normalize_spec(kind, params):
    if kind not in KINDS or not isinstance(params,dict):
        raise ValueError("Unknown job kind or invalid parameters")
    defaults=DEFAULTS[kind]
    unknown=set(params)-set(defaults)
    if unknown:
        raise ValueError("Unknown parameters: "+", ".join(sorted(unknown)))
    merged={**defaults,**params}
    if kind=="inference" and merged["arrival_rate"] is not None and "clients" not in params:
        merged["clients"]=1
    for key,value in merged.items():
        expected=defaults[key]
        if expected is None or isinstance(expected,float):
            if value is None and expected is None:
                continue
            if type(value) not in (float,int) or not math.isfinite(value):
                raise ValueError(f"{key} must be a finite number")
        elif type(value) is not type(expected):
            raise ValueError(f"{key} must be {type(expected).__name__}")
        elif isinstance(value,list) and (not value or any(type(v) is not int for v in value)):
            raise ValueError(f"{key} must be a nonempty integer list")
    if kind=="benchmark":
        BenchmarkConfig(**merged)
    elif kind=="precision":
        if merged["amp_precision"] not in ("amp-fp16","amp-bf16"):
            raise ValueError("amp_precision must be amp-fp16 or amp-bf16")
        sizes=merged["batch_sizes"]
        if len(sizes)>8 or len(set(sizes))!=len(sizes) or any(not 1<=b<=256 for b in sizes):
            raise ValueError("batch_sizes must contain 1-8 distinct values in 1-256")
        BenchmarkConfig(**{k:v for k,v in merged.items() if k not in ("batch_sizes","repeats","amp_precision")},
                        precision=merged["amp_precision"])
    elif kind=="inference":
        InferenceConfig(**merged)
        if merged["requests"]>10000 or merged["mock_base_ms"]>1000 or merged["mock_item_ms"]>1000:
            raise ValueError("API inference is limited to 10000 requests and mock service settings <=1000 ms")
    elif kind=="storage":
        if not 1<=merged["reads"]<=merged["records"]:
            raise ValueError("reads must fit dataset")
    elif kind=="pipeline":
        PipelineConfig(**{k:v for k,v in merged.items() if k!="records"})
        if (merged["warmup"]+merged["steps"])*merged["batch_size"]>merged["records"]:
            raise ValueError("Dataset too small for full measured and warmup batches")
    caps={"batch_size":256,"steps":2000,"warmup":100,"threads":16,"records":65536,"repeats":10,"workers":8}
    for key,cap in caps.items():
        if key in merged and (merged[key]>cap or merged[key]<(1 if key=="repeats" or key=="records" else 0)):
            raise ValueError(f"{key} is outside API limits")
    if "seed" in merged and not 0<=merged["seed"]<2**32:
        raise ValueError("seed must fit unsigned 32-bit range")
    return merged

def _flags(params):
    flags=[]
    for key,val in params.items():
        flag="--"+("rate" if key=="arrival_rate" else key.replace("_","-"))
        if val is None or val is False:
            continue
        if val is True:
            flags.append(flag)
        elif isinstance(val,list):
            flags.extend([flag,*map(str,val)])
        else:
            flags.extend([flag,str(val)])
    return flags

def build_commands(kind, params, job_dir):
    params=normalize_spec(kind,params)
    root=Path(job_dir).resolve()
    prefix=[sys.executable,"-B","-m","tensorlab"]
    output=["--output",str(root/"results")]
    if kind in ("benchmark","precision","inference"):
        command={"benchmark":"run","precision":"compare","inference":"infer"}[kind]
        return [prefix+[command]+_flags(params)+output]
    data=str(root/"dataset")
    prep=prefix+["dataset","--path",data,"--records",str(params["records"]),"--seed",str(params["seed"])]
    body={k:v for k,v in params.items() if k!="records"}
    return [prep,prefix+[kind,"--dataset",data]+_flags(body)+output]

