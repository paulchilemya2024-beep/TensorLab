# TensorLab v1.0

An experimental AI infrastructure performance laboratory. **v1.0 is a release candidate with real native CUDA validation and successful CPU CI; GPU container and dedicated runner validation are pending.** This release benchmarks a small, original synthetic convolutional neural network, not model accuracy.

## Quick start (PowerShell)

Use a PyTorch-supported Python version. If installation fails on Python 3.14, install Python 3.12 or 3.13 and use that interpreter to create the virtual environment.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m tensorlab inspect
```

Install PyTorch using the command for your OS and intended CPU or CUDA build from https://pytorch.org/get-started/locally/ (run the command with your virtual environment's Python). For a CPU-first setup, install the optional dependency with `python -m pip install -e ".[torch]"` inside your environment. Verify that the inspect command reports CUDA available before requesting GPU benchmarks. A working NVIDIA driver alone does not establish that PyTorch can use CUDA.

```powershell
.\.venv\Scripts\python.exe -m tensorlab run --device cpu --workload inference --batch-size 16 --steps 100
.\.venv\Scripts\python.exe -m tensorlab run --device cuda --workload training --batch-size 32 --steps 200
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Each result directory contains JSON metadata, summary CSV, batch latency CSV, and resource sampling CSV. No external datasets are downloaded. A unique run ID prevents overwriting previous output.

## Measurement methodology

- Fixed seed and fixed synthetic tensors on the selected device, 32x32 RGB images, 10 classes.
- FP32 master parameters and inputs; AMP uses operation-specific reduced precision. TF32 is disabled on CUDA. Training includes forward, cross-entropy loss, backward, and SGD update; inference uses inference mode.
- Warmup is excluded from the measurement window.
- Each GPU batch is synchronized for wall-clock latency; throughput is samples / measured window. This represents serial latency-oriented execution, not maximum asynchronous GPU throughput.
- CPU and GPU metrics are sampled on a background thread; samples describe global host or physical GPU usage, not only this process. CUDA peak allocated/reserved memory describes PyTorch allocations.
- Sampling can be empty for very short runs. Unsupported GPU metrics and missing dependencies are represented as null or unavailable, never fabricated.
- Compare runs with the same workload, batch size, steps, seed, software, and hardware. Timing is not guaranteed deterministic.

## Roadmap

1. v0.1: benchmark engine, hardware inventory, structured results and tests.
2. v0.2: FP32 vs mixed precision experiment and comparison report (implemented).
3. v0.3: dataset and storage bottlenecks (implemented).
4. v0.4: concurrent inference and load testing (implemented).
5. v0.5: Docker and FastAPI controller (implemented).
6. v0.6: Prometheus and Grafana (implemented).
7. v0.7: Kubernetes orchestration (implemented).
8. v0.8: reproducible automation, quality gates, and CI/CD (implemented).
9. v0.9: SLO capacity grids, efficiency analysis, and profiling (implemented).
10. v1.0: release readiness, CUDA regression workflow and technical documentation (authored; remote execution pending).

See docs/architecture.md for the present architecture and planned components.


## v0.2: Precision comparisons

Run these after installing compatible PyTorch (2.5 or newer) and verifying availability with the inspect command. Start with modest batch sizes on a 4 GB GPU.

```powershell
.\.venv\Scripts\python.exe -m tensorlab run --device cuda --workload training --precision amp-fp16 --batch-size 16 --steps 100
.\.venv\Scripts\python.exe -m tensorlab compare --device cuda --workload training --batch-sizes 16 32 64 --warmup 10 --steps 100 --repeats 3
.\.venv\Scripts\python.exe -m tensorlab compare --device cpu --amp-precision amp-bf16 --batch-sizes 4 8 --steps 30 --repeats 2
```

The last command is a CPU experiment and may use emulated BF16; it is not equivalent to CUDA FP16. The comparison command creates a unique experiment directory containing individual run artifacts, comparison.json, comparison.csv and a human-readable report.md. Throughput speedup = AMP samples/sec / FP32 samples/sec. P95 latency speedup = FP32 P95 / AMP P95. Allocated memory savings = (1 - AMP allocated / FP32 allocated) * 100. Missing or invalid pairs are not treated as zero. Nonzero exit status indicates invalid, partial or failed experiments.

The native CUDA BF16 check uses PyTorch support detection; GTX 1650 users should use FP16 for the CUDA AMP comparison. Mixed precision does not guarantee faster execution or lower memory on every model or hardware configuration.

See docs/precision-experiments.md for methodology.

## v0.3: Storage and data-loading bottlenecks

Run the dataset and storage commands without PyTorch:

```powershell
py -m tensorlab dataset --path datasets\demo --records 8192
py -m tensorlab verify-dataset --path datasets\demo
py -m tensorlab storage --dataset datasets\demo --reads 8192 --repeats 3
```

Use a fresh dataset path; creation will never overwrite existing files. The 8192-record dataset is 24 MiB. Verification warms the OS cache. The benchmark reads buffered records; it is not a physical drive or cold-cache measurement.

After installing PyTorch and confirming CUDA availability:

```powershell
.\.venv\Scripts\python.exe -m tensorlab pipeline --dataset datasets\demo --device cuda --source disk --workers 2 --prefetch 2 --pin-memory --steps 100
.\.venv\Scripts\python.exe -m tensorlab pipeline-sweep --dataset datasets\demo --device cuda --sources disk ram --workers 0 2 --prefetches 2 4 --pin off on --steps 100 --repeats 2
.\.venv\Scripts\python.exe -m tensorlab pipeline-sweep --dataset datasets\demo --device cpu --sources disk ram --workers 0 2 --steps 30 --repeats 2
```

The pipeline measures exposed loader wait, synchronized transfer, and compute separately. It uses FP32 to isolate input-pipeline effects. All requested batches must fit the dataset, including warmup. Worker processes use spawn; prefetch applies only to positive worker counts. RAM mode may increase memory usage with spawned workers. Pinning is restricted to CUDA.

Reports include phase CSV and raw JSON per run, sweep CSV/JSON and Markdown report with failed trials. Compare identical settings and treat cache state as an uncontrolled variable. See docs/data-pipeline.md and examples/local-storage for the actual buffered-read smoke experiment.

## v0.4: Concurrent inference and load sweeps

Run the scheduler with the dependency-free mock backend (simulated service time; NOT GPU inference performance):

```powershell
py -m tensorlab infer --backend mock --requests 120 --clients 8 --workers 1 --max-batch 4
py -m tensorlab infer-sweep --backend mock --requests 120 --clients 1 4 8 --workers 1 --batch-sizes 1 4 --repeats 2
py -m tensorlab infer-sweep --backend mock --requests 120 --rates 100 800 --workers 1 --batch-sizes 1 --queue-capacity 8 --repeats 2
```

Use PyTorch for actual model inference after verifying the environment:

```powershell
.\.venv\Scripts\python.exe -m tensorlab infer --device cuda --requests 400 --clients 8 --workers 1 --max-batch 4
.\.venv\Scripts\python.exe -m tensorlab infer-sweep --device cuda --requests 400 --clients 1 4 8 --workers 1 2 --batch-sizes 1 4 --repeats 2
.\.venv\Scripts\python.exe -m tensorlab infer --device cuda --precision amp-fp16 --requests 400 --rate 100 --queue-capacity 32
```

Closed loop uses concurrent clients with one outstanding request each. An explicit rate selects open-loop arrivals independently of completion; use one producer (infer automatically chooses clients=1, sweep rates supersede the client list). Queue capacity is bounded. Warmup is excluded, requests are device-resident synthetic inputs, no network is measured. Workers have separate model copies and (CUDA only) streams; start with one worker on limited VRAM.

Reports include request/batch CSV, JSON telemetry, throughput, P50/P95/P99, queue wait, service time, schedule lag, rejection rate, and SLO success across all attempts. Percentiles exclude failed/rejected requests. Results in examples/local-inference are actual mock scheduler experiments, not GPU measurements. See docs/concurrency.md for methodology.

## v0.5: Persistent API and container deployment

Local standalone API (Python 3.12 or another supported interpreter recommended):

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[api-test]"
.\.venv\Scripts\python.exe -m uvicorn tensorlab.api:create_app --factory --host 127.0.0.1 --port 8000 --workers 1
```

Open http://127.0.0.1:8000/docs for Swagger and http://127.0.0.1:8000/health for worker health. This is a trusted local API without authentication. Do not expose it to the internet. PyTorch is optional for storage or mock inference jobs; install a compatible Torch package for real AI jobs.

Submit a job in another PowerShell window:

```powershell
$body = @{kind="inference";parameters=@{backend="mock";requests=120;clients=4;max_batch=4}} | ConvertTo-Json -Depth 4
$job = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/jobs -ContentType "application/json" -Body $body
Invoke-RestMethod "http://127.0.0.1:8000/jobs/$($job.id)"
Invoke-RestMethod "http://127.0.0.1:8000/jobs/$($job.id)/artifacts"
```

Other JSON examples: {"kind":"storage","parameters":{"records":8192,"reads":8192}}; {"kind":"benchmark","parameters":{"device":"cuda","workload":"training"}}; {"kind":"precision","parameters":{"device":"cuda","batch_sizes":[16,32]}}; {"kind":"pipeline","parameters":{"device":"cuda","workers":2,"pin_memory":true}}.

Run the controller in Docker after starting Docker Desktop:

```powershell
docker compose up --build -d
docker compose logs -f
```

For CUDA, use the GPU overlay instead (requires working NVIDIA GPU runtime and compatible host):

```powershell
docker compose -f compose.yaml -f compose.gpu.yaml up --build -d
```

Both publish the API only to localhost:8000. Data persists in a named volume. Stop with the corresponding compose down command (without -v to preserve state). Jobs execute as subprocesses in the controller container; Kubernetes/per-job containers are future milestones. CPU/GPU Docker execution still requires runtime validation.

If FastAPI and PyTorch are unavailable, run the tested standalone worker demo:

```powershell
py -m tensorlab.job_demo --state state-demo
```

See docs/control-plane.md for endpoint details, operational limits and state lifecycle. The sample in examples/local-control-plane records two real subprocess jobs, one storage and one simulated inference. Full HTTP tests and Docker smoke tests are configured for CI but have not yet run remotely.

## v0.6: Prometheus and Grafana monitoring

After starting Docker Desktop, choose a private Grafana password in your shell (do not commit the password). Start the CPU stack:

```powershell
$env:GRAFANA_ADMIN_PASSWORD = Read-Host "Choose a private Grafana admin password"
docker compose -f compose.yaml -f compose.monitoring.yaml up --build -d
```

For a GPU-enabled Docker environment, instead use:

```powershell
docker compose -f compose.yaml -f compose.gpu.yaml -f compose.monitoring.yaml up --build -d
```

- Grafana: http://127.0.0.1:3000 (admin and the password you chose). Open TensorLab > TensorLab | Infrastructure Performance.
- Prometheus: http://127.0.0.1:9090 (query tensorlab_exporter_collection_success and inspect Targets).
- API: http://127.0.0.1:8000/docs
- Metrics: http://127.0.0.1:8000/metrics

The stack provisions its Prometheus data source and 20-panel dashboard automatically. Both monitoring ports are loopback-only. All components have named persistent volumes; stop with the same compose files and down (without -v). An existing Grafana volume retains its original admin password. This is a local prototype, not a public unauthenticated deployment.

Try real host telemetry without FastAPI, Docker or PyTorch:

```powershell
py -m tensorlab.job_demo --state state-demo
py -m tensorlab.metrics_demo --state state-demo
```

CPU/RAM/GPU and queue metrics update live. Throughput and latency are latest completed-job gauges, not streaming per-request metrics; the dashboard indicates result age and separates simulated service metrics from PyTorch metrics. See docs/monitoring.md for exact units, missing-data behavior and limitations. Actual standalone metrics from this machine are preserved in examples/local-monitoring. CPU/GPU monitoring Compose definitions passed static checks; live Prometheus/Grafana execution is pending.

## v0.7: Kubernetes execution

The API now supports a local subprocess executor (default) or an in-cluster Kubernetes Job executor. Every accepted Kubernetes benchmark is a separate Job with one isolated Pod, shared artifact volume, explicit CPU/RAM limits, optional NVIDIA GPU reservation, active deadline and no retries. The single controller still processes one active job at a time.

### Offline plan

```powershell
py -m tensorlab.kube_plan --kind benchmark --params-json '{"device":"cuda","workload":"training"}'
kubectl kustomize k8s
```

Neither command creates cluster resources. The plan is a sample manifest, not an API-submitted job; do not manually apply it and expect it to appear in the SQLite job registry. Use the API for tracked execution.

### Deployment (when a trusted cluster is configured)

1. Start Docker and configure a local Kubernetes cluster (or a trusted remote cluster). Confirm kubectl config current-context. Ensure the namespace has a default StorageClass and sufficient capacity.
2. Build the CPU image and, if required, the CUDA image:

```powershell
docker build -t tensorlab:1.0-cpu .
docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu126 -t tensorlab:1.0-cuda .
```

Make both images visible to the cluster: load them into the local cluster or publish to your authorized registry and change the image URLs in k8s/controller.yaml (deployment image plus CPU/GPU worker environment variables). Docker Desktop and other clusters may not share the same image store. The CUDA image is optional for CPU-only work. NVIDIA GPU support requires the NVIDIA device plugin and GPU-capable node/runtime.

3. Render and validate the manifests, then intentionally deploy:

```powershell
kubectl kustomize k8s
kubectl apply -k k8s --dry-run=server
kubectl apply -k k8s
kubectl -n tensorlab rollout status deployment/tensorlab-controller --timeout=180s
kubectl -n tensorlab port-forward service/tensorlab-controller 8000:8000
```

4. Use the previous API examples, and run python scripts/smoke_api.py in another shell. Check kubectl -n tensorlab get jobs,pods,pvc. The service is ClusterIP; use local port-forward, not public access. The existing /metrics endpoint exposes controller telemetry and completed job report metrics.

The provided 5 GiB ReadWriteOnce claim is for a single-node development cluster. A multi-node cluster needs a storage backend with ReadWriteMany and a compatible shared filesystem for SQLite locking, or a future redesign using object storage and a remote database. Do not share the state PVC with multiple controllers. Keep one replica and Recreate strategy. In Kubernetes mode, auto resolves to CPU intentionally; ask explicitly for CUDA (FP16 precision comparison requires CUDA; CPU can compare BF16). Jobs request one GPU on CUDA and no GPU on CPU; all request 1 CPU / 1 GiB and limit 2 CPUs / 4 GiB. Adjust workload settings to resource limits.

Live Kubernetes execution is not verified locally (kubectl has no current context and Docker is stopped). Tests verify generated manifests, simulated Kubernetes lifecycle and actual local worker subprocess/artifacts. No multi-node distributed model training, horizontal job concurrency, or node-wide GPU telemetry is claimed. See docs/kubernetes.md.

## v0.8: Automated suites and CI/CD

Portable smoke suite (storage + simulated inference; no PyTorch needed):

```powershell
py -m tensorlab.suite run --spec suites/smoke.json --output results/baseline --machine-tag local-laptop
py -m tensorlab.suite run --spec suites/smoke.json --output results/candidate --machine-tag local-laptop
py -m tensorlab.suite compare --baseline results/baseline/suite.json --candidate results/candidate/suite.json --output results/regression
```

Each run requires a fresh output directory and stores the actual per-job result artifacts, per-trial metrics, median/min/max, environment metadata and configuration fingerprint. The comparison refuses failed suites, incomplete trials or different environment/config fingerprints. Exit code 0 = pass; 2 = quality failure or regression; 3 = inconclusive comparison. The portable tolerance rules are deliberately broad because cached I/O and desktop scheduling fluctuate. Same-code repeatability is not evidence of an optimization.

For real CUDA benchmarks (requires compatible CUDA PyTorch):

```powershell
.\.venv\Scripts\python.exe -m tensorlab.suite run --spec suites/cuda.json --output results/cuda-baseline --machine-tag local-gtx1650
```

The GitHub Actions workflows are deliberately separated:

- ci.yml: Windows/Linux matrix, actual CPU PyTorch integration, portable benchmark quality checks and artifacts, Python package build/check, Compose/Prometheus/Grafana integration and real kind cluster smoke.
- performance.yml: manually dispatched dedicated self-hosted performance runner labelled tensorlab-perf, with explicit prior baseline run ID. First run establishes a baseline; mismatched profiles or hardware do not pass.
- release.yml: version tag matching the package (for example v0.8.0) calls the CI workflow; after success builds CPU/CUDA images, smoke-tests the exact CPU image and delivers version-tagged images to GHCR. CUDA image build is not GPU validation. No production deployment, public registry push or remote workflow run has been performed.

See docs/ci-cd.md for quality gates, workflows, artifact retention and execution limitations. Actual local reports in examples/local-ci demonstrate two repeated portable suites and regression gate. Historical version sample manifests and results are preserved; current plans regenerate v1.0 image tags.

## v0.9: Scalability and profiling

Start with the dependency-free local mock service, then use a real PyTorch model after verifying CUDA:

```powershell
py -m tensorlab.scaling --backend mock --device cpu --rates 100 250 450 650 850 --workers 1 2 --duration 3 --holdout-duration 5 --output results/scale-mock
py -m tensorlab.scaling --backend torch --device cuda --rates 25 50 100 200 --workers 1 2 --duration 3 --holdout-duration 5 --max-batch 4 --output results/scale-cuda
py -m tensorlab dataset --path datasets/demo --records 8192
py -m tensorlab.profiling storage --dataset datasets/demo --access sequential --output results/profile-sequential
py -m tensorlab.profiling storage --dataset datasets/demo --access random --output results/profile-random
py -m tensorlab.profiling torch --device cuda --workload inference --batch-size 8 --output results/profile-cuda
```

Use the same interpreter where PyTorch is installed for the CUDA commands. Choose fresh output directories. The scale report separately identifies exploratory and confirmed tested rates, not maximum sustainable capacity. Mock results are not GPU measurements. See docs/scaling-and-profiling.md and the actual local evidence under examples/local-scaling and examples/local-profiling.

## v1.0 release guide

- Run `py -B -m tensorlab.preflight results/preflight.json` to check dependencies, GPU, Docker and Kubernetes.
- See [release guide](docs/release-guide.md) for real CUDA benchmark and GitHub CI/CD instructions.
- Read the [technical article](docs/technical-article.md), [architecture](docs/architecture.md) and [release notes](RELEASE_NOTES.md).
- Evidence from the actual local release check is in examples/release-verification. Previous experiment artifacts are explicitly historical. No real CUDA or live cluster results are included.
## Demo walkthrough

The companion silent 42-second AVI presents actual local evidence, architecture, scaling diagnostics and the CI/CD workflow. It is an artifact-driven visual walkthrough rather than a live screen recording. To regenerate, install Pillow in a compatible Python environment and run `python scripts/make_demo.py path/to/demo.avi`. The output uses MJPEG AVI; player compatibility may vary.

## Published experiment evidence

This repository contains selected historical and release verification summaries. Full per-request raw runs and machine-local logs are not included in the public source tree. Re-run the documented commands to regenerate them. See [examples/README.md](examples/README.md).

## Real GTX 1650 validation

See [real GPU measurements](docs/gpu-validation.md) and [structured evidence](examples/gpu-validation/summary.json): 18 valid paired training runs, 12 CUDA inference trials, and five passing targeted CUDA tests. The published historical mock results remain explicitly separate. GPU CI and CUDA container smoke tests are not claimed.
