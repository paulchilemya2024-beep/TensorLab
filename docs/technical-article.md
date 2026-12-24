# Building TensorLab: benchmarking the infrastructure behind AI

**Technical article | December 2026**

AI model quality is only one part of deploying a useful model. Engineers also have to understand how quickly requests are processed, how much memory a workload consumes, whether data loading leaves a device idle, and how the system behaves when demand rises. TensorLab is an experimental platform designed to make those questions measurable.

## Architecture

TensorLab separates measurement from orchestration. A Python/PyTorch workload executes a small synthetic convolutional network with a fixed seed. The benchmark engine records throughput and synchronized latency; a resource sampler collects host and GPU telemetry. Structured reports preserve run configuration, measurement scope and individual observations. A FastAPI controller manages allowlisted jobs and their artifacts; Docker provides CPU and CUDA images, while Kubernetes support defines per-job execution. Prometheus and Grafana provide metrics collection and visualization. The CI workflows run quality gates before versioned image delivery.

```mermaid
flowchart LR
  U[CLI or HTTP client] --> C[FastAPI job controller]
  U --> E[Benchmark engine]
  C --> J[Local subprocess or Kubernetes Job]
  J --> E
  E --> M[PyTorch CPU or CUDA]
  E --> R[Raw timing and resource artifacts]
  C --> P[Prometheus metrics]
  P --> G[Grafana]
  R --> Q[Reports and regression gates]
  CI[GitHub Actions] --> Q
  CI --> D[CPU and CUDA container images]
```

The benchmark engine is independent of the dashboard. That distinction matters: telemetry availability and workflow success must not be mistaken for model performance. The system preserves raw measurements to enable independent inspection.

## Precision, data, and load

For GPU comparison, the platform pairs FP32 and automatic mixed precision (FP16) runs, alternates execution order and repeats the experiment. Training includes forward, backward and optimizer update; inference excludes the optimizer. CUDA timings are synchronized. Warmups are excluded. These choices allow a controlled comparison, but they do not establish peak asynchronous GPU throughput. No actual mixed-precision speedup is reported in this release because the local Python interpreter does not have PyTorch installed.

The data pipeline breaks latency into exposed loader wait, transfer and compute. A separate buffered-storage experiment uses deterministic synthetic records. Sequential and random access are compared without pretending that cached buffered reads reveal raw disk performance.

The concurrent inference scheduler offers requests at a configured open-loop target rate. A bounded queue and dynamic batching expose how overload changes rejection and scheduled latency. Rather than selecting the best throughput observed, the scalability grid requires all repeated exploration trials to pass a service-level gate, then independently confirms the candidate using longer trials.

## What the experiments actually showed

A local v0.9 mock service experiment offered five target rates (100, 250, 450, 650 and 850 requests per second) with one or two workers. Twenty exploratory runs and four confirmation runs were recorded. The gate required at least 95% of all attempted requests to meet a 100 ms scheduled latency requirement, at most 1% rejected, no service failures, and successful-request scheduled P95 at most 100 ms.

| Workers | Highest passing exploratory target | Holdout passed | Confirmed tested rate |
|---:|---:|---:|---:|
| 1 | 450 rps | 1/2 | Unconfirmed |
| 2 | 450 rps | 2/2 | 450 rps |

The results do not establish maximum sustainable capacity. One worker failed independent confirmation, so there is no valid cross-worker confirmed-capacity speedup. Two workers were confirmed at 450 offered requests per second only for this mock configuration and these short trials.

In a separate Python cProfile run, 8,192 sequential reads took 0.0889 s and 8,192 seeded random reads took 0.3797 s. Random access was about 4.27 times longer **in these profiled trials**. This is an observation with profiling overhead and uncontrolled operating-system caching. It is not a physical storage throughput or repeatable causal speedup claim.

These experiments demonstrate how the tooling finds and communicates bottlenecks without inventing GPU results. Public experiment summaries are available in examples/local-scaling and examples/local-profiling; the raw per-request archive is retained separately.

## CI/CD and regression testing

Functional CI checks that code runs on multiple operating systems and supported Python versions. The portable benchmark suite additionally tests repeatability, quality thresholds and artifact exports. Container workflows build and smoke-test an image before delivery. A GPU-specific manual workflow uses a dedicated trusted runner to execute FP32 training, AMP training and concurrent CUDA inference. The candidate can compare against a prior baseline artifact only when configuration and environment fingerprints match.

This adds a second kind of quality gate: a change can pass functional tests and still cause a measurable performance regression. The tolerance thresholds are initial policies; calibrating them requires repeated real GPU experiments under stable system conditions.

## Next steps

The local GPU inventory identifies an NVIDIA GeForce GTX 1650 with 4 GiB of VRAM. PyTorch and the API test dependencies could not be installed in the available Python environment; the Docker engine was offline and no Kubernetes context existed. Consequently, real CUDA benchmarks, live deployment, remote CI and registry publishing remain unverified. This honest boundary is as important as the design itself.

The next goal is to run the full CUDA experiment matrix on an isolated machine, generate an actual FP32 versus mixed-precision comparison, calibrate performance regression thresholds, and validate deployment and observability end to end.

## Reproducibility

Read docs/release-guide.md for the local commands and experiment prerequisites. The repository preserves the benchmark code, versioned configurations, selected local summary artifacts, tests and CI definitions. The project measures synthetic workloads, not production model accuracy or user-facing service performance.
