"""Record actual platform readiness without installing software or launching workloads."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

from tensorlab.hardware import inspect_hardware


def probe(args):
    if not shutil.which(args[0]):
        return {"status": "unavailable", "detail": "command missing"}
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=15,
                                errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return {"status": "ready" if result.returncode == 0 else "blocked",
                "detail": (result.stdout + result.stderr).strip()[:1000], "exit_code": result.returncode}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "blocked", "detail": str(exc)[:1000]}


def check():
    hardware = inspect_hardware()
    return {
        "hardware": hardware,
        "dependencies": {name: importlib.util.find_spec(name) is not None
                         for name in ("torch", "fastapi", "httpx", "psutil")},
        "cuda_workload": "ready" if hardware["torch"].get("cuda_available") else "blocked",
        "docker": probe(["docker", "version", "--format", "{{.Server.Version}}"]),
        "kubernetes_context": probe(["kubectl", "config", "current-context"]),
        "note": "A ready probe is not an end-to-end deployment or benchmark result."
    }


if __name__ == "__main__":
    result = check()
    payload = json.dumps(result, indent=2)
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload + "\n", encoding="utf-8")
    print(payload)
