# v0.6 monitoring protocol

The FastAPI lifespan starts a background telemetry sampler. It refreshes a cached Prometheus text exposition every two seconds by default; scrape requests return cached text rather than running GPU detection or disk scans. Prometheus scrapes every five seconds. Grafana reads Prometheus from its provisioned data source. The dashboard shows 20 panels with distinct batch, request, mock, storage and pipeline units.

## Metric semantics

- Live host CPU ratio, total minus available RAM bytes, visible physical GPU utilization ratio, GPU memory bytes and temperature Celsius. The sampler prefers psutil; native Windows/Linux fallback supports the standalone demo. CPU utilization is omitted until a delta is available. Container scope may represent its Linux VM rather than the physical Windows host. GPU metrics represent all visible physical GPU usage, not process-specific usage.
- Live SQLite queue counts by finite kind/status labels, configured active capacity, worker state and oldest active job age. Job IDs and error messages are never labels.
- Completed-run gauges are derived from the most recent succeeded job per kind, and per torch/mock backend for inference. They remain until a new successful result arrives. A result age panel exposes staleness; unavailable, malformed or missing numeric data is omitted rather than filled with fabricated zeros. Failed/incomplete results are not substituted for successful results. End-to-end inference latency percentiles include only successful requests; reliability uses all attempts.
- GPU total/used memory converts MiB to bytes. Latency converts milliseconds to seconds. Storage converts MiB/s to bytes/s and remains buffered application throughput rather than physical drive bandwidth. AMP speedup is a dimensionless ratio.
- During jobs, only host and job metrics update continuously. Training/inference latency and throughput are completed-run summaries, NOT continuously streamed request-level metrics or Prometheus histograms. Existing benchmark artifacts retain detailed per-step records. Mock metrics never use the torch backend label.
- State is read from SQLite with one fixed query per job type/backend; latest report JSON is cached by job ID and replaced when a newer job succeeds. No API secrets, file paths or high-cardinality request IDs are exported.
- Exporter collection success and sample timestamp expose collector failures. Prometheus also supplies its own scrape up metric. No alert receiver is configured.

## Deployment

Monitoring is an optional Compose overlay. Prometheus and Grafana have named data volumes, bind only to localhost and provision configuration read-only. Prometheus retains seven days. Set a private GRAFANA_ADMIN_PASSWORD before startup. This is a trusted local prototype, not an authenticated multi-tenant monitoring system. Docker daemon, container network, Prometheus scrape and Grafana provisioning must be checked by running the services; static validation alone is insufficient.

References: https://prometheus.io/docs/instrumenting/exposition_formats/ and https://grafana.com/docs/grafana/latest/administration/provisioning/

