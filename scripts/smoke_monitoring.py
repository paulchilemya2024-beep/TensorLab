"""Validate live scrape and dashboard provisioning after Compose startup."""
import base64
import json
import os
import time
from urllib.parse import urlencode
from urllib.request import Request,urlopen

def request(url,headers=None):
    with urlopen(Request(url,headers=headers or {}),timeout=5) as response:
        return json.load(response)

def eventually(fn,timeout=120):
    end=time.monotonic()+timeout
    error=None
    while time.monotonic()<end:
        try:
            value=fn()
            if value: return value
        except (OSError,ValueError,KeyError) as exc:
            error=exc
        time.sleep(2)
    raise RuntimeError("Monitoring component did not become ready") from error

def main():
    def scrape():
        q=urlencode({"query":"tensorlab_exporter_collection_success"})
        data=request("http://127.0.0.1:9090/api/v1/query?"+q)
        return any(float(row["value"][1])==1 for row in data["data"]["result"])
    eventually(scrape)
    auth=base64.b64encode(("admin:"+os.environ["GRAFANA_ADMIN_PASSWORD"]).encode()).decode()
    def dashboard():
        data=request("http://127.0.0.1:3000/api/dashboards/uid/tensorlab-infrastructure",
                     {"Authorization":"Basic "+auth})
        return len(data["dashboard"]["panels"])==20
    eventually(dashboard)
    print("Prometheus scrape and 20-panel Grafana provisioning verified")

if __name__=="__main__":
    main()

