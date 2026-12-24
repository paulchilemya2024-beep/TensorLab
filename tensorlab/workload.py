from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
import time
import uuid
from .hardware import inspect_hardware
from .metrics import summarize
from .monitor import ResourceMonitor

def import_torch():
    try:
        import torch
        return torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is not installed. See README.md for setup.") from exc

def resolve_device(config, torch):
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable in this PyTorch installation")
    device = "cuda" if config.device == "cuda" or (
        config.device == "auto" and torch.cuda.is_available()) else "cpu"
    if config.precision == "amp-fp16" and device != "cuda":
        raise RuntimeError("amp-fp16 requires CUDA; use --precision amp-bf16 for CPU")
    if config.precision == "amp-bf16" and device == "cuda":
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("Native CUDA BF16 is unavailable; use amp-fp16 or fp32")
    return device

def make_model(torch, device):
    nn = torch.nn
    model = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
                          nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1),
                          nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)),
                          nn.Flatten(), nn.Linear(64, 10)).to(device=device, dtype=torch.float32)
    return model

def run_benchmark(config):
    torch = import_torch()
    nn = torch.nn
    device = torch.device(resolve_device(config, torch))
    torch.manual_seed(config.seed)
    torch.set_num_threads(config.threads)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
        torch.cuda.empty_cache()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    model = make_model(torch, device)
    model.train(config.workload == "training")
    inputs = torch.randn(config.batch_size, 3, 32, 32, device=device, dtype=torch.float32)
    targets = torch.randint(0, 10, (config.batch_size,), device=device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01) if config.workload == "training" else None
    loss_fn = nn.CrossEntropyLoss()
    dtype = {"fp32": None, "amp-fp16": torch.float16, "amp-bf16": torch.bfloat16}[config.precision]
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0) if (
        optimizer is not None and config.precision == "amp-fp16") else None
    actual_updates = 0
    last_value = None

    def count_update(*args, **kwargs):
        nonlocal actual_updates
        actual_updates += 1

    if optimizer is not None:
        optimizer.register_step_post_hook(count_update)

    def autocast():
        if dtype is None:
            return nullcontext()
        return torch.autocast(device_type=device.type, dtype=dtype)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def step():
        nonlocal last_value
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            with autocast():
                loss = loss_fn(model(inputs), targets)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            last_value = loss.detach()
        else:
            with torch.inference_mode(), autocast():
                last_value = model(inputs)

    for _ in range(config.warmup):
        step()
    sync()
    actual_updates = 0
    scale_before = scaler.get_scale() if scaler else None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    hardware = inspect_hardware()
    monitor = ResourceMonitor(config.sample_interval)
    latencies = []
    monitor.start()
    try:
        window_start = time.perf_counter()
        for _ in range(config.steps):
            start = time.perf_counter()
            step()
            sync()
            latencies.append((time.perf_counter() - start) * 1000)
        elapsed = time.perf_counter() - window_start
    finally:
        samples = monitor.stop()
    summary = summarize(latencies, config.batch_size, elapsed)
    summary["cuda_peak_allocated_bytes"] = (torch.cuda.max_memory_allocated(device)
                                             if device.type == "cuda" else None)
    summary["cuda_peak_reserved_bytes"] = (torch.cuda.max_memory_reserved(device)
                                            if device.type == "cuda" else None)
    finite = bool(torch.isfinite(last_value).all().item())
    parameters_finite = all(bool(torch.isfinite(p).all().item()) for p in model.parameters())
    skipped = config.steps - actual_updates if optimizer is not None else None
    validation = {"finite_final_output_or_loss": finite,
                  "finite_parameters": parameters_finite,
                  "optimizer_updates": actual_updates if optimizer is not None else None,
                  "skipped_optimizer_updates": skipped,
                  "initial_measured_grad_scale": scale_before,
                  "final_grad_scale": scaler.get_scale() if scaler else None,
                  "final_training_loss": float(last_value.item()) if optimizer is not None and finite else None,
                  "valid_for_comparison": finite and parameters_finite and not skipped}
    return {"schema_version": 2, "run_id": uuid.uuid4().hex,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "device": str(device), "precision": config.precision, "model": "tiny_cnn_32x32",
            "dataset": "synthetic_device_resident", "config": asdict(config),
            "hardware": hardware, "summary": summary, "validation": validation,
            "batch_latencies_ms": latencies, "resource_samples": samples}


