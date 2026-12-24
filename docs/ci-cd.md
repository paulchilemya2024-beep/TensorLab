# TensorLab CI/CD and reproducible performance engineering

## Pipeline design

Changes and pull requests trigger CI with least-privilege contents read. The Windows/Linux Python matrix tests business logic and API. A pinned CPU PyTorch package exercises real CPU model integration. A portable quality suite executes actual local storage and mock scheduler workloads with fixed experiment configuration, repeated trials, output validation and retained artifacts. Package delivery builds a source distribution and wheel, validates metadata and checks the installed CLI. Docker Compose integration validates API, metrics scrape and Grafana dashboard provisioning. The kind job uses an isolated one-node cluster and CI-only volume (never use the hostPath overlay in production) to exercise the real Kubernetes control plane and Job worker. All these remote checks are configured, not run here.

```mermaid
flowchart LR
    P[Push or PR] --> M[Windows Linux tests]
    P --> B[Portable benchmark quality]
    P --> W[Wheel and source build]
    P --> C[Compose monitoring smoke]
    P --> K[kind Job smoke]
    M --> G[CI pass gate]
    B --> G
    W --> G
    C --> G
    K --> G
    T[Version tag] --> G
    G --> I[Build versioned CPU and CUDA images]
    I --> S[Smoke exact CPU image]
    S --> R[GHCR delivery]
```

## Performance CI versus correctness CI

Hosted runners vary; regular CI gates correctness, complete trials, finite required metrics and per-trial bounds, not cross-machine performance. A standalone dedicated runner workflow is manual only. Configure a trusted single self-hosted runner labelled tensorlab-perf, provision Python and suitable GPU driver (CUDA profile), and restrict access to trusted refs/operators. Never run untrusted PR code on a self-hosted runner. The workflow installs dependencies in a fresh virtual environment, saves reports for 30 days and optionally downloads a specified successful prior run's tensorlab-performance-report artifact. Concurrent runs are serialized.

Report fingerprint compares normalized configuration and environment (machine tag, OS, Python, CPU, CPU count, available RAM detection, Torch/CUDA and GPU identity/memory). This is a guard against obvious mismatch, not proof of identical system load, physical machine identity, driver state or storage cache. Use a stable dedicated machine, fixed power/thermal settings, identical software and no background workload. GPU profile explicitly selects CUDA; portable profile uses mock service and buffered storage. All run inputs are allowlisted. Repeated case order reverses across trials to reduce ordering effects.

Quality bounds apply to every trial; failed/missing/nonfinite required measurements fail the suite. A comparison accepts only passed, matching reports with complete expected aggregates. For higher-is-better metrics deterioration = baseline minus candidate; lower-is-better = candidate minus baseline. Allowed deterioration is max(abs(baseline)*relative_threshold/100, absolute_tolerance). A zero baseline uses absolute tolerance; percent is undefined. Medians and min/max of repeated valid trials are visible; this is a threshold gate, not statistical significance testing. Candidate improvement is negative deterioration. No automatic baseline overwrite, no cherry-picking only passing trials.

Actual local portable suites used identical code and the same laptop, two independent 3-repeat suites (18 total jobs). This demonstrates workflow repeatability and gate behavior, not a measured improvement introduced by a code change. Buffered I/O varied near the configured 40% threshold; mock throughput remained relatively stable. The test includes deliberately failing regression and incompatible-report fixtures. Raw reports are preserved in examples/local-ci. CUDA trials remain unverified.

## Continuous delivery

Release is triggered by an explicit version tag, verifies package/tag agreement and requires reusable CI to finish first. It builds both CPU and CUDA images, tests the exact CPU image, authenticates to GHCR using repository-scoped GITHUB_TOKEN with packages:write only in publish job, publishes versioned CPU/CUDA tags and uploads image digests. CUDA build does not establish GPU runtime behavior. No mutable latest tag, production secrets, or automatic deployment configured. No images have been published. Tags are not intrinsically immutable; protect release tags and restrict package write access. A registry failure after one push can yield partial publication; inspect digests and retry carefully. Dependency constraints and tagged base images are not a fully digest-locked or hermetic supply chain. Production release should add vulnerability scanning/signing and pinned dependencies/actions.

## Local verification

- CI matrix, package and release workflow definitions are authored but no GitHub Actions run has occurred.
- Docker engine unavailable and kubectl has no cluster context; no images, HTTP integration, monitoring services, real Kubernetes Job or GHCR upload were run.
- kubectl kustomize renders the base and CI overlay offline. The CI overlay binds one local PV for the disposable kind node.
- Local 51-test suite (42 pass, 9 dependency skips); actual local portable report and regression gate verified.
- GitHub Docs on artifact retention and publishing: https://docs.github.com/en/actions/concepts/workflows-and-actions/workflow-artifacts and https://docs.github.com/en/actions/tutorials/publish-packages/publish-docker-images . kind image loading: https://kind.sigs.k8s.io/docs/user/quick-start .
