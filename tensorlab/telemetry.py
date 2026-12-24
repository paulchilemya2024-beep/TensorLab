"""System-wide CPU/RAM and visible physical GPU telemetry."""
import ctypes
import os
from pathlib import Path
import sys
from .hardware import gpu_snapshot

def _windows_times():
    from ctypes import wintypes
    idle,kernel,user=wintypes.FILETIME(),wintypes.FILETIME(),wintypes.FILETIME()
    if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle),ctypes.byref(kernel),ctypes.byref(user)):
        raise OSError("GetSystemTimes failed")
    def value(ft): return (ft.dwHighDateTime<<32)|ft.dwLowDateTime
    total=value(kernel)+value(user)
    return total,total-value(idle)

def _windows_memory():
    from ctypes import wintypes
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_=[("dwLength",wintypes.DWORD),("dwMemoryLoad",wintypes.DWORD)]+[
            (name,ctypes.c_ulonglong) for name in ("ullTotalPhys","ullAvailPhys","ullTotalPageFile",
                    "ullAvailPageFile","ullTotalVirtual","ullAvailVirtual","ullAvailExtendedVirtual")]
    data=MEMORYSTATUSEX()
    data.dwLength=ctypes.sizeof(data)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(data)):
        raise OSError("GlobalMemoryStatusEx failed")
    return data.ullTotalPhys,data.ullTotalPhys-data.ullAvailPhys

def _linux_times():
    values=list(map(int,Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
    total=sum(values)
    idle=values[3]+values[4]
    return total,total-idle

def _linux_memory():
    values={line.split(":")[0]:int(line.split()[1])*1024 for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith(("MemTotal:","MemAvailable:"))}
    return values["MemTotal"],values["MemTotal"]-values["MemAvailable"]

class HostSampler:
    def __init__(self):
        self.previous=None
        try:
            import psutil
            self.psutil=psutil
        except ImportError:
            self.psutil=None

    def sample(self, include_gpu=True):
        cpu=total=used=None
        try:
            if self.psutil is not None:
                reading=self.psutil.cpu_percent(interval=None)
                if self.previous is not None: cpu=reading/100
                self.previous=True
                memory=self.psutil.virtual_memory()
                total,used=memory.total,memory.total-memory.available
            elif os.name=="nt" or sys.platform.startswith("linux"):
                current=_windows_times() if os.name=="nt" else _linux_times()
                if self.previous is not None:
                    elapsed=current[0]-self.previous[0]
                    if elapsed>0: cpu=max(0,min(1,(current[1]-self.previous[1])/elapsed))
                self.previous=current
                total,used=(_windows_memory() if os.name=="nt" else _linux_memory())
        except (OSError,ValueError,IndexError,KeyError,AttributeError):
            pass
        return {"cpu_ratio":cpu,"memory_total_bytes":total,"memory_used_bytes":used,"gpus":gpu_snapshot() if include_gpu else []}


