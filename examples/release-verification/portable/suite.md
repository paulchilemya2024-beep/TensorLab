# TensorLab suite report
Status: passed

| case | metric | direction | unit | valid_trials | requested_trials | median | min | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| buffered-storage | sequential_mib_s | higher | MiB/s | 3 | 3 | 1786 | 1566 | 1823 |
| buffered-storage | random_mib_s | higher | MiB/s | 3 | 3 | 248.3 | 199.7 | 309.6 |
| mock-single | completed_rps | higher | requests/s | 3 | 3 | 229.8 | 228.3 | 230.2 |
| mock-single | p95_latency_ms | lower | ms | 3 | 3 | 17.9 | 17.88 | 17.95 |
| mock-single | failure_pct | lower | percentage points | 3 | 3 | 0 | 0 | 0 |
| mock-single | rejection_pct | lower | percentage points | 3 | 3 | 0 | 0 | 0 |
| mock-batched | completed_rps | higher | requests/s | 3 | 3 | 517.1 | 510.4 | 527.8 |
| mock-batched | p95_latency_ms | lower | ms | 3 | 3 | 7.656 | 7.638 | 8.227 |
| mock-batched | failure_pct | lower | percentage points | 3 | 3 | 0 | 0 | 0 |
| mock-batched | rejection_pct | lower | percentage points | 3 | 3 | 0 | 0 | 0 |

Medians are repeated local measurements; mock service and buffered file reads are not GPU performance.
