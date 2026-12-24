# Architecture

## Implemented through v0.9

```mermaid
flowchart TD
    CLI[CLI and validated config] --> W[PyTorch workload]
    CLI --> I[Hardware inventory]
    CLI --> C[Paired precision runner]
    C --> W
    C --> B[Comparison JSON CSV and Markdown]
    W --> M[Resource sampler]
    W --> T[Batch timings and summaries]
    T --> E[Exporter]
    M --> E
    I --> E
    E --> R[JSON and CSV results]
```

The workload owns its measured window. A background sampler gathers CPU and GPU telemetry. The exporter is separate from the benchmark hot path.

## Target architecture (future work)

```mermaid
flowchart TD
    API[FastAPI controller] --> K[Kubernetes jobs]
    K --> W[Containerized training and inference]
    W --> P[Prometheus]
    P --> G[Grafana]
    W --> R[Benchmark artifacts]
    R --> A[Automated reports]
```

Kubernetes per-job orchestration is implemented in v0.7; cluster execution is pending verification. HTTP controller and CPU/GPU Compose definitions are implemented in v0.5; runtime validation is pending.



## v0.3 data pipeline

```mermaid
flowchart LR
    D[Deterministic uint8 record file] --> S[Buffered seek/read test]
    D --> X[Disk or RAM dataset]
    X --> L[DataLoader workers and prefetch]
    L --> P[Optional pinned batches]
    P --> T[CPU or synchronized CUDA transfer]
    T --> C[FP32 compute]
    S --> R[Storage JSON CSV Markdown]
    L --> M[Phase timings]
    T --> M
    C --> M
    M --> B[Pipeline run and sweep artifacts]
```

## v0.4 concurrent inference

```mermaid
flowchart LR
    A[Closed-loop clients or paced producer] --> Q[Bounded request queue]
    Q --> W1[Worker replica and batch collector]
    Q --> W2[Optional worker replica]
    Q --> X[Explicit queue reject]
    W1 --> E[CPU or CUDA stream]
    W2 --> E
    E --> R[Per-request and batch timings]
    X --> R
    R --> S[Latency throughput and SLO reports]
```

## v0.5 local control plane

```mermaid
flowchart TD
    U[REST client / Swagger] --> API[FastAPI controller]
    API --> DB[Persistent SQLite queue]
    DB --> W[Single background worker]
    W --> P[Isolated CLI subprocess]
    P --> A[Job reports and logs]
    A --> API
    API --> U
```

Compose packages the API, queue and benchmark worker inside one local container with persistent state. CPU and CUDA wheel build configurations are separate. No arbitrary container or shell commands accepted.

## v0.6 monitoring stack

```mermaid
flowchart LR
    H[Host CPU RAM and GPU] --> E[Cached metric exporter]
    J[SQLite job state] --> E
    R[Latest completed reports] --> E
    E --> P[Prometheus scrape and time series]
    P --> G[Provisioned Grafana dashboard]
```

Host and queue telemetry is sampled live; benchmark result gauges update upon successful job completion.

## v0.7 Kubernetes mode

```mermaid
flowchart TD
    A[FastAPI controller and SQLite queue] --> K[Kubernetes Batch API]
    K --> J[Job with CPU or GPU requests]
    J --> P[Isolated benchmark Pod]
    P --> V[Shared PVC reports and completion marker]
    V --> A
    A --> M[Completed metrics and artifact API]
```

One active job at a time; Kubernetes schedules each job Pod onto an eligible node.

## v0.8 reproducible automation

Suite configurations drive the durable local executor, collect repeated observations and evaluate per-trial quality bounds. Baseline and candidate reports compare only when configuration and environment fingerprints match. CI publishes artifacts; versioned release delivery is gated by CI. See docs/ci-cd.md.

## Scaling and diagnostic path (v0.9)

```mermaid
flowchart LR
    S[Rate and worker grid] --> E[Repeated open-loop trials]
    E --> Q{All SLO gates pass?}
    Q -->|Yes, highest passing target| H[Independent longer confirmation]
    Q -->|No| R[Grid evidence]
    H --> R
    R --> A[Capacity and efficiency report]
    P[Separate profiling command] --> I[Buffered storage cProfile]
    P --> T[PyTorch operator trace]
    I --> D[Diagnostic artifacts]
    T --> D
```

The profiler is intentionally separate from regular benchmark timing. Scaling currently runs via CLI and exports files; the existing control plane and dashboard are preserved but do not provide a new scaling-job UI.
