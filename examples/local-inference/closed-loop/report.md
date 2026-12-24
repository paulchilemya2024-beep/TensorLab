# Concurrent inference sweep

Backend: mock; status: complete
Mock results measure a simulated service, not ML/GPU performance.

| Clients | Workers | Max batch | Target rps | Observed trials | Completed rps | P95 ms | Reject % | SLO % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | N/A | 2/2 | 229.37 | 4.59 | 0.00 | 100.00 |
| 1 | 1 | 4 | N/A | 2/2 | 64.31 | 16.27 | 0.00 | 100.00 |
| 4 | 1 | 1 | N/A | 2/2 | 232.68 | 17.59 | 0.00 | 100.00 |
| 4 | 1 | 4 | N/A | 2/2 | 531.09 | 7.67 | 0.00 | 100.00 |
| 8 | 1 | 1 | N/A | 2/2 | 231.58 | 35.39 | 0.00 | 100.00 |
| 8 | 1 | 4 | N/A | 2/2 | 539.24 | 15.02 | 0.00 | 100.00 |

Medians of trial metrics; latency percentiles only include successful requests. SLO success denominator includes all attempts.
