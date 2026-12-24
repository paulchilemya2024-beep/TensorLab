# TensorLab suite report
Status: passed

| case | metric | direction | unit | valid_trials | requested_trials | median | min | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| buffered-storage | sequential_mib_s | higher | MiB/s | 3 | 3 | 1321 | 949.1 | 1692 |
| buffered-storage | random_mib_s | higher | MiB/s | 3 | 3 | 177.3 | 130.3 | 178.2 |
| mock-single | completed_rps | higher | requests/s | 3 | 3 | 225.6 | 224.8 | 227.2 |
| mock-single | p95_latency_ms | lower | ms | 3 | 3 | 18.03 | 17.93 | 18.2 |
| mock-single | failure_pct | lower | percentage points | 3 | 3 | 0 | 0 | 0 |
| mock-single | rejection_pct | lower | percentage points | 3 | 3 | 0 | 0 | 0 |
| mock-batched | completed_rps | higher | requests/s | 3 | 3 | 520.2 | 518.2 | 527.7 |
| mock-batched | p95_latency_ms | lower | ms | 3 | 3 | 7.693 | 7.625 | 7.754 |
| mock-batched | failure_pct | lower | percentage points | 3 | 3 | 0 | 0 | 0 |
| mock-batched | rejection_pct | lower | percentage points | 3 | 3 | 0 | 0 | 0 |

Medians are repeated local measurements; mock service and buffered file reads are not GPU performance.
