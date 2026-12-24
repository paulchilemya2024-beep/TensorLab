# Real GPU validation: NVIDIA GeForce GTX 1650

Local TensorLab v1.0 release candidate. This report replaces no historical mock-service evidence. Results are actual native CUDA workloads on one laptop, not production, GPU container, or self-hosted CI measurements.

## Environment

- GPU: NVIDIA GeForce GTX 1650, 4,096 MiB VRAM, compute capability 7.5; NVIDIA driver 621.47.
- Windows 11, Python 3.12.10, PyTorch 2.11.0+cu128, CUDA runtime build 12.8.
- Offline installation from compatible cached wheels into a dedicated virtual environment; no system-wide package changes.
- A deterministic 4x4 CUDA matrix operation was verified before benchmarking.
- Source revision: `a8e64ceca1bef79b2b0985ffec8d8621547cbe55`; native benchmark modules unchanged from the published release candidate.

## Training: FP32 vs automatic mixed precision (FP16)

Synthetic 32x32 CNN, device-resident data, SGD, 10 warmup and 100 measured synchronous steps per run, fixed seed 42, 2 CPU threads, alternating FP32/AMP order. Three matched pairs at each batch size; 18 training runs, all valid with finite loss/parameters and all measured optimizer updates completed.

| Batch | FP32 median samples/s | AMP median samples/s | Median paired AMP/FP32 ratio | FP32 peak allocated (MiB) | AMP peak allocated (MiB) | Median memory savings |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1513.4 | 953.1 | 0.688x | 23.68 | 19.46 | 17.82% |
| 16 | 2836.0 | 2143.4 | 0.853x | 26.34 | 21.54 | 18.21% |
| 32 | 7185.3 | 4925.0 | 0.657x | 34.81 | 25.72 | 26.11% |

FP16 AMP reduced PyTorch peak allocated memory but lowered the median paired throughput ratio at all three tested batch sizes. A distinct memory/performance trade-off, not a claim that FP16 is always slower. The ratio is the median of paired ratios, not the ratio of the displayed medians. Inputs and master parameters remain FP32; autocast selects reduced precision for eligible operations. Results vary across runs (background load, thermal state, GPU clocks, synchronization and framework overhead). No model-accuracy conclusion.

### Host and device telemetry

The short training windows produced 14 host/GPU sampling records across 18 runs. Host CPU median 58.5% and observed GPU utilization range 4.0-44.0%; observed physical GPU memory use 105-127 MiB. These represent sampled system/physical-device usage rather than isolated model usage. Some short runs have no telemetry samples. The allocator peak metrics in the table are available for all trials.

## Closed-loop concurrent CUDA inference

FP32, same original synthetic CNN, one worker, 160 requests per trial, 5 warmup batches, 3 repeats per configuration, 100 ms SLO; 12 trials. In-process scheduler, not HTTP or remote inference.

| Clients | Max batch | Median completed requests/s | Median P95 latency (ms) | Median mean batch size | Median rejection/failure |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 472.0 | 2.90 | 1.00 | 0.0% / 0.0% |
| 1 | 4 | 58.4 | 28.88 | 1.00 | 0.0% / 0.0% |
| 4 | 1 | 566.9 | 10.53 | 1.00 | 0.0% / 0.0% |
| 4 | 4 | 1540.2 | 3.68 | 4.00 | 0.0% / 0.0% |

At four clients, the batched configuration delivered 2.72x the median completed throughput and 65.1% lower median P95 latency than max batch 1. The one-client max-batch-4 case was slower: the request cannot fill a larger batch, so the scheduler waits. Every trial completed without failure or rejection; each configuration had median SLO success of 100%. Short run medians are not maximum sustainable capacity.

## Profiling and validation

- FP32 CUDA diagnostic: batch 8, 5 warmup, 10 measured steps. PyTorch exported operator diagnostics and a Chrome trace; nonzero CUDA device times were observed. Profiling overhead is excluded from normal timing comparisons.
- All five targeted CUDA tests passed: FP16 training, pinned host memory data pipeline, concurrent torch inference, CUDA profiler trace, and CUDA workload execution.
- Earlier GitHub Actions CI passed 9/9 jobs, including real CPU container and kind cluster smoke tests. The GPU-specific runner workflow and CUDA container delivery have not yet been exercised.

## Reproduce

Use the CUDA-enabled PyTorch environment (the measured run used Python 3.12.10 and 2.11.0+cu128). From the repo root:

```powershell
python -m tensorlab inspect
python -m tensorlab compare --device cuda --workload training --batch-sizes 8 16 32 --warmup 10 --steps 100 --repeats 3 --threads 2 --sample-interval 0.5 --output results/precision
python -m tensorlab infer-sweep --backend torch --device cuda --precision fp32 --clients 1 4 --workers 1 --batch-sizes 1 4 --requests 160 --warmup 5 --repeats 3 --threads 2 --slo-ms 100 --sample-interval 0.5 --output results/inference
python -m tensorlab.profiling torch --device cuda --workload inference --batch-size 8 --warmup 5 --steps 10 --threads 2 --output results/profile
```

The public structured summary is in `examples/gpu-validation/summary.json`. Full local raw benchmark records, CUDA trace, and test output are retained separately. This is a measured release-candidate milestone; GPU CI, CUDA-container smoke tests and repeatable regression-baseline calibration remain next steps.

