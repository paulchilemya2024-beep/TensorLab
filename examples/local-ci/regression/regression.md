# TensorLab regression report
Status: passed

| case | metric | unit | direction | baseline | candidate | deterioration | tolerance | regression_pct | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| buffered-storage | sequential_mib_s | MiB/s | higher | 1321 | 996.4 | 324.5 | 528.4 | 24.56 | passed |
| buffered-storage | random_mib_s | MiB/s | higher | 177.3 | 108.6 | 68.7 | 70.93 | 38.74 | passed |
| mock-single | completed_rps | requests/s | higher | 225.6 | 225.3 | 0.2514 | 67.68 | 0.1114 | passed |
| mock-single | p95_latency_ms | ms | lower | 18.03 | 18.26 | 0.2295 | 7.212 | 1.273 | passed |
| mock-single | failure_pct | percentage points | lower | 0 | 0 | 0 | 0 | N/A | passed |
| mock-single | rejection_pct | percentage points | lower | 0 | 0 | 0 | 0 | N/A | passed |
| mock-batched | completed_rps | requests/s | higher | 520.2 | 529.1 | -8.912 | 156.1 | -1.713 | passed |
| mock-batched | p95_latency_ms | ms | lower | 7.693 | 7.549 | -0.1442 | 3.077 | -1.874 | passed |
| mock-batched | failure_pct | percentage points | lower | 0 | 0 | 0 | 0 | N/A | passed |
| mock-batched | rejection_pct | percentage points | lower | 0 | 0 | 0 | 0 | N/A | passed |

Medians are repeated local measurements; mock service and buffered file reads are not GPU performance.
