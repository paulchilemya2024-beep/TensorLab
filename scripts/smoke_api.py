"""HTTP smoke test for the Compose controller (requires a running API)."""
import json
import time
from urllib.request import Request,urlopen

BASE="http://127.0.0.1:8000"

def get(path):
    with urlopen(BASE+path,timeout=10) as response:
        return json.load(response)

def post(path,body):
    request=Request(BASE+path,data=json.dumps(body).encode(),headers={"Content-Type":"application/json"},method="POST")
    with urlopen(request,timeout=10) as response:
        if response.status!=202: raise RuntimeError(f"Unexpected status {response.status}")
        return json.load(response)

def main():
    assert get("/health")["status"]=="ok"
    job=post("/jobs",{"kind":"storage","parameters":{"records":64,"reads":32,"repeats":1}})
    id=job["id"]
    deadline=time.monotonic()+60
    while time.monotonic()<deadline:
        job=get("/jobs/"+id)
        if job["status"] in ("succeeded","failed","cancelled","interrupted"): break
        time.sleep(.25)
    assert job["status"]=="succeeded",job
    reports=get(f"/jobs/{id}/artifacts")["artifacts"]
    name=next(a["name"] for a in reports if a["name"].endswith("storage.json"))
    assert get(f"/jobs/{id}/artifacts/{name}")["reads"]==32
    print("API health, submission, polling and download passed")

if __name__=="__main__":
    main()

