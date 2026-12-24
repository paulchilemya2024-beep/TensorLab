# TensorLab suite report
Status: passed

| case | metric | direction | unit | valid_trials | requested_trials | median | min | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| buffered-storage | sequential_mib_s | higher | MiB/s | 3 | 3 | 996.4 | 790.5 | 1003 |
| buffered-storage | random_mib_s | higher | MiB/s | 3 | 3 | 108.6 | 85.2 | 128.1 |
| mock-single | completed_rps | higher | requests/s | 3 | 3 | 225.3 | 225.1 | 226.3 |
| mock-single | p95_latency_ms | lower | ms | 3 | 3 | 18.26 | 18 | 18.35 |
| mock-single | failure_pct | lower | percentage points | 3 | 3 | 0 | 0 | 0 |
| mock-single | rejection_pct | lower | percentage points | 3 | 3 | 0 | 0 | 0 |
| mock-batched | completed_rps | higher | requests/s | 3 | 3 | 529.1 | 495.1 | 532.5 |
| mock-batched | p95_latency_ms | lower | ms | 3 | 3 | 7.549 | 7.543 | 8.298 |
| mock-batched | failure_pct | lower | percentage points | 3 | 3 | 0 | 0 | 0 |
| mock-batched | rejection_pct | lower | percentage points | 3 | 3 | 0 | 0 | 0 |

Medians are repeated local measurements; mock service and buffered file reads are not GPU performance.
