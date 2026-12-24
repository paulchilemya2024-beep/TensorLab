# Release guide: TensorLab 1.0

TensorLab 1.0 is a locally validated release candidate for a portable AI performance lab. This is not a production deployment or a certified GPU benchmark result.

## 1. Run portable verification

From the extracted repository root on Windows PowerShell:

```powershell
py -B -m tensorlab.preflight results/preflight.json
py -B -m unittest discover -s tests -v
py -B -m tensorlab.suite run --spec suites/smoke.json --output results/portable --machine-tag my-laptop
```

The preflight is read-only except for the optional JSON output. Mock inference simulates the service, not the GPU model.

## 2. Enable actual CUDA benchmarking

Use a supported Python version, such as 3.12, and a CUDA-capable PyTorch wheel from https://pytorch.org/get-started/locally/. On Windows, install Python 3.12 separately if needed, then create an isolated environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[api-test]"
# Install the CUDA PyTorch wheel using the official selector's command in this environment.
.\.venv\Scripts\python.exe -m tensorlab inspect
.\.venv\Scripts\python.exe -m tensorlab compare --device cuda --workload training --batch-sizes 8 16 32 --steps 100 --repeats 3 --output results/precision
.\.venv\Scripts\python.exe -m tensorlab.suite run --spec suites/gpu-regression.json --output results/gpu-baseline --machine-tag gtx1650
.\.venv\Scripts\python.exe -m tensorlab.suite run --spec suites/gpu-regression.json --output results/gpu-candidate --machine-tag gtx1650
.\.venv\Scripts\python.exe -m tensorlab.suite compare --baseline results/gpu-baseline/suite.json --candidate results/gpu-candidate/suite.json --output results/gpu-regression
```

Stop if inspect reports CUDA unavailable. Use the same driver, Python, PyTorch, device and stable machine tag. Driver versions are now included in the fingerprint; older reports without this field must be regenerated. Compare meaningful code revisions; same-code comparisons quantify repeatability, not optimization. The baseline and candidate must both satisfy quality thresholds. GPU performance tolerances are provisional, not calibrated on real GPU runs.

## 3. Containers and monitoring

Start Docker Desktop manually and confirm docker info works. Set GRAFANA_ADMIN_PASSWORD to a unique password of your choice in the current shell. See the README for Compose commands. GPU Compose requires NVIDIA GPU access in Docker. Check health, submit a job and inspect Prometheus/Grafana before claiming deployment success. Kubernetes requires a configured test cluster, image availability and (for GPU jobs) device plugin/runtime support. Do not deploy into a production cluster.

## 4. GitHub CI/CD

The repository includes:
- Ordinary CI: Windows/Linux unit tests on Python 3.12/3.13, real CPU integration tests, benchmark and scaling artifacts, package tests, Docker smoke, Kubernetes smoke.
- Tag-based release: CI gate, versioned CPU/CUDA images, CPU image smoke and GHCR delivery. Building a CUDA image is not CUDA execution.
- Manually dispatched GPU workflow: default branch only, dedicated Linux runner labeled tensorlab-gpu, Python 3.12 and NVIDIA driver, pinned PyTorch CUDA build. Configure the gpu-benchmark environment with required reviewers and protected default branch. Use a dedicated isolated machine for trusted code only; never expose a personal self-hosted runner to untrusted pull requests on a public repository. No secrets are needed beyond normal repository token permissions.

Run the GPU workflow without a baseline_run_id first to collect a baseline. For a later trusted run on the same environment, provide the prior successful run's numeric ID within artifact retention. Candidate is compared with that artifact; a failed regression or incomparable baseline fails the job. The dry-run workflow is authored but has not been dispatched.

## 5. Publish after verification

Create or identify the intended repository, inspect the files for private data, choose visibility and license, commit and open a PR to run CI. Review all failures and fix them. After successful trusted GPU and integration checks, tag v1.0.0 only when ready to publish images. The public repository is prepared as a release candidate, not a tagged stable release. Both manual self-hosted performance workflows require an isolated trusted Linux runner and a protected gpu-benchmark environment.

