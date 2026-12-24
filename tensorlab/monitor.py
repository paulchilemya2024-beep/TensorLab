import threading
import time
from .telemetry import HostSampler

class ResourceMonitor:
    """System-wide host and visible GPU samples, with native fallback if psutil is unavailable."""
    def __init__(self, interval):
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thread = None
        self._start = None

    def start(self):
        self._start = time.perf_counter()
        self._thread = threading.Thread(target=self._collect, daemon=True)
        self._thread.start()

    def _collect(self):
        sampler=HostSampler()
        sampler.sample(include_gpu=False)
        while not self._stop.wait(self.interval):
            sampled_at=time.perf_counter()-self._start
            sample=sampler.sample()
            cpu=sample["cpu_ratio"]
            used,total=sample["memory_used_bytes"],sample["memory_total_bytes"]
            self.samples.append({"elapsed_s":sampled_at,"host_cpu_pct":cpu*100 if cpu is not None else None,
                                 "host_ram_pct":used/total*100 if used is not None and total else None,
                                 "gpus":sample["gpus"]})

    def stop(self):
        self._stop.set()
        if self._thread:self._thread.join()
        return self.samples

