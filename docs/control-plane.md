# v0.5 local control plane

## Architecture

One FastAPI controller owns one persistent SQLite database and one sequential worker. The controller validates typed job kinds and parameters, persists each enqueue, executes only internal TensorLab CLI commands using subprocess argument arrays with shell disabled, and writes results to a unique job directory. Jobs run inside the controller container when launched through Compose; v0.5 is not a Docker-per-job scheduler and does not mount the Docker socket. Benchmark isolation is process-level, not a security sandbox.

The state directory contains jobs.sqlite3, controller.lock and jobs/<id>/{job.log,results/,dataset/}. Only result JSON, CSV, Markdown and the job log are exposed. Dataset generation is private to the job; no arbitrary paths or commands are accepted. A state directory lock prevents multiple controller processes using one queue.

## API contract

- GET /health — worker availability (not CUDA readiness)
- GET /hardware — host/container hardware detection
- POST /jobs — {kind, parameters}, HTTP 202; 422 invalid inputs, 429 active queue at capacity
- GET /jobs — optional status filter and limit 1-100
- GET /jobs/{id} — full persisted job state
- POST /jobs/{id}/cancel — cancel queued job or request active cancellation
- GET /jobs/{id}/artifacts — relative report names and sizes
- GET /jobs/{id}/artifacts/{name} — scoped downloadable artifact

Kinds: benchmark (training or inference), precision (FP32/AMP sweep), inference (concurrent load), storage (generate dataset and read benchmark), pipeline (generate dataset and profile loading/computation). Parameters map to corresponding earlier CLI commands, except arbitrary path/output parameters are forbidden. See README examples.

## Operational limitations

Local trusted-user prototype: no authentication, TLS, multi-tenant isolation, external queue, automatic retention or distributed scheduling. Bind to localhost only. Queue capacity is active jobs, not disk quota; state grows until the operator archives/removes it. Do not expose to an untrusted network. SQLite status survives restart; jobs still marked running are set interrupted rather than silently rerun. Queued jobs resume. Cancellation and timeout terminate worker processes and attempt to terminate descendants if psutil is present, but hard crashes cannot guarantee process-tree cleanup. Docker init handles child reaping inside the container. Never share a state volume between controllers. Single Uvicorn worker only.

CPU container uses Python 3.12 and torch CPU wheels. GPU overlay builds CUDA 12.6 wheel variant and requests one NVIDIA GPU with Docker Compose. Host GPU support requires compatible driver/runtime and GPU-enabled Docker Desktop/WSL2 or Linux setup. Container access and exact GPU performance require runtime verification. No privileged mode, host Docker socket, or host filesystem mount required.

References: FastAPI lifespan and testing, https://fastapi.tiangolo.com/advanced/events/ ; Docker GPU reservations, https://docs.docker.com/compose/how-tos/gpu-support/ .

