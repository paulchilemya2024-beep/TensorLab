# v0.8 local verification

- Windows 11 / Python 3.14.3. 51 tests: 42 passed, 9 skipped (eight PyTorch integrations, one FastAPI HTTP test), zero failures.
- Actual same-code baseline and candidate, each three cases with three repeats (18 actual storage/mock subprocess jobs). Both passed quality gates. Regression exited 0: all 10 metric checks passed, not a claim of speed optimization.
- Baseline/candidate mock-batched median: 520.23 / 529.14 completed requests/s (simulated service). Random buffered storage 177.32 / 108.62 MiB/s, 38.74% lower and just inside broad 40% tolerance; I/O not stable enough to claim a speed improvement.
- Kubernetes CI overlay rendered using kubectl kustomize after moving it to a sibling directory (cycle fixed).
- Docker engine unavailable; no current Kubernetes context; Python package build tooling absent. Workflow package/container/remote tests and registry publishing not executed. No GitHub push.

# v0.9 local verification

- 58 tests executed: 47 passed, 11 skipped, zero failures. PyTorch and FastAPI HTTP test dependencies unavailable in the tested interpreter.
- 20 exploratory trials (5 rates x 2 worker counts x 2 repeats), followed by 4 holdout trials. Mock service only. 450 offered requests/s was the highest all-pass exploratory target for both counts. One worker passed 1/2 independent holdouts (unconfirmed); two workers passed 2/2 (confirmed tested rate 450 rps). No ratio is reported because the one-worker reference was unconfirmed.
- Storage cProfile, 8192 reads from existing 24 MiB synthetic dataset: sequential 0.0889 s and seeded random 0.3797 s profiled elapsed. Single run per mode, overhead and OS cache included; not physical disk speed or proof of a repeatable speedup.
- No real CUDA or live container/cluster performance results. No remote CI or registry publication. The local examples contain raw scaling artifacts and text/CSV/JSON profile results; machine-local binary profiler files are excluded.

- Additional CI-style mock grid smoke completed locally (both configurations confirmed at the 250 rps test ceiling, single short confirmation per configuration); Kubernetes overlay rendered successfully. Compose configuration was checked with an ephemeral validation password, not a deployment.

# v1.0 local release verification

- Windows 11, Python 3.14.3; NVIDIA GTX 1650 detected, 4096 MiB. PyTorch, FastAPI, httpx and psutil absent. Package installation/index queries found no usable distribution in the available environment. Docker engine unavailable; WSL probe denied access; no Kubernetes context.
- 62 tests executed: 51 passed, 11 skipped, zero failures (see examples/release-verification/tests.txt).
- Fresh portable suite: all nine jobs passed (three cases, three repetitions). Mock single-request batch median completed throughput 229.8 requests/s, P95 17.90 ms; mock dynamic-batch median completed throughput 517.1 requests/s, P95 7.656 ms. This is mock scheduling performance, not GPU inference or a controlled production speedup. Raw results and suite report included.
- Compose monitoring configuration and Kubernetes CI overlay rendering both returned exit 0; these are static checks, not running containers/cluster. Actual CUDA workload and GPU CI comparison remain unverified. No public registry or GitHub repository update.
- Historical v0.9 scaling and storage results are retained and identified as such in technical article.
- New GPU suite configuration validated without CUDA. Workflow source authored but remote workflow not executed.
