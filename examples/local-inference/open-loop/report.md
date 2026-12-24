# Concurrent inference sweep

Backend: mock; status: complete
Mock results measure a simulated service, not ML/GPU performance.

| Clients | Workers | Max batch | Target rps | Observed trials | Completed rps | P95 ms | Reject % | SLO % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 100.00 | 2/2 | 100.44 | 4.62 | 0.00 | 100.00 |
| 1 | 1 | 1 | 800.00 | 2/2 | 235.29 | 38.26 | 63.75 | 36.25 |

Medians of trial metrics; latency percentiles only include successful requests. SLO success denominator includes all attempts.
