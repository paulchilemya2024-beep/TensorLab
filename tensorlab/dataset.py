"""Deterministic, fixed-width uint8 records, independent of PyTorch."""
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time

RECORD_BYTES = 3 * 32 * 32
DATA_FILE = "images.bin"
MANIFEST = "manifest.json"

def create_dataset(root, records=8192, seed=42):
    if not 1 <= records <= 1_000_000:
        raise ValueError("records must be between 1 and 1,000,000")
    root = Path(root).resolve()
    root.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root.parent).free < records * RECORD_BYTES + 1024 * 1024:
        raise OSError("Insufficient disk space")
    root.mkdir(exist_ok=False)
    rng = random.Random(seed)
    digest = hashlib.sha256()
    start = time.perf_counter()
    with (root / DATA_FILE).open("xb") as f:
        for i in range(0, records, 256):
            block = rng.randbytes(min(256, records - i) * RECORD_BYTES)
            f.write(block)
            digest.update(block)
        f.flush()
        os.fsync(f.fileno())
    elapsed = time.perf_counter() - start
    manifest = {"schema_version": 1, "records": records, "seed": seed, "shape": [3,32,32],
                "dtype": "uint8", "record_bytes": RECORD_BYTES, "bytes": records * RECORD_BYTES,
                "sha256": digest.hexdigest(), "generation_s": elapsed,
                "generation_mib_s": records * RECORD_BYTES / (1024**2 * elapsed)}
    (root / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest

def load_manifest(root):
    root = Path(root)
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    count = manifest.get("records")
    if (manifest.get("schema_version") != 1 or not isinstance(count, int) or count < 1
        or manifest.get("record_bytes") != RECORD_BYTES or manifest.get("shape") != [3,32,32]
        or manifest.get("dtype") != "uint8" or manifest.get("bytes") != count * RECORD_BYTES):
        raise ValueError("Invalid dataset manifest")
    if (root / DATA_FILE).stat().st_size != manifest["bytes"]:
        raise ValueError("Dataset size does not match manifest")
    return manifest

def verify_dataset(root):
    manifest = load_manifest(root)
    digest = hashlib.sha256()
    with (Path(root) / DATA_FILE).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != manifest["sha256"]:
        raise ValueError("Dataset checksum mismatch")
    return manifest

class RecordDataset:
    """Map-style Dataset, pickle-safe for Windows spawn; each worker owns its disk handle."""
    def __init__(self, root, source):
        if source not in ("disk", "ram"):
            raise ValueError("source must be disk or ram")
        self.path = str(Path(root).resolve() / DATA_FILE)
        self.count = load_manifest(root)["records"]
        self.source = source
        self._handle = None
        self._pid = None
        self._data = Path(self.path).read_bytes() if source == "ram" else None

    def __len__(self):
        return self.count

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_handle"] = state["_pid"] = None
        return state

    def close(self):
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def record(self, index):
        if not 0 <= index < self.count:
            raise IndexError(index)
        offset = index * RECORD_BYTES
        if self._data is not None:
            result = self._data[offset:offset + RECORD_BYTES]
        else:
            if self._handle is None or self._pid != os.getpid():
                self.close()
                self._handle = open(self.path, "rb")
                self._pid = os.getpid()
            self._handle.seek(offset)
            result = self._handle.read(RECORD_BYTES)
        if len(result) != RECORD_BYTES:
            raise OSError("Short dataset record")
        return result

    def __getitem__(self, index):
        import torch
        pixels = torch.frombuffer(bytearray(self.record(index)), dtype=torch.uint8)
        return pixels.reshape(3,32,32).float().div_(255), index % 10

