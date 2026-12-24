# Buffered storage experiment

Cache not flushed; these are application-level reads, not SSD bandwidth.

| Access | Median MiB/s | Median P95 record ms |
|---|---:|---:|
| sequential | 2052.47 | 0.0006 |
| random | 77.77 | 0.0718 |
