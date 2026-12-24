# Scaling and profiling methodology

## Load grid

Configured target rates are offered by the open-loop local scheduler. For each worker/rate pair, repeat a fixed number of attempted requests (rounded up from rate times nominal duration). Actual elapsed time includes scheduling and drain effects; reported completed throughput is distinct from the offered target. Alternate the grid order between repeats to reduce simple order bias. Keep batching, queue capacity, precision, service and hardware constant.

Default gates: at least 95% of all attempts complete within 100 ms of scheduled arrival, rejection at most 1%, no service failures, and scheduled P95 latency among successful requests at most 100 ms. All exploratory repeats must pass before a rate is eligible. Select the highest eligible tested rate per worker count, then run a separate longer holdout at that rate. All holdout trials must pass to confirm the candidate. A failed confirmation remains unconfirmed, not zero and not an automatic fallback to a smaller rate. A pass at the highest configured grid rate is right-censored. Results are not statistically certified SLA guarantees or maximum sustainable capacity.

Median exploratory metrics include achieved throughput, queue and scheduled latency, batch size, process CPU seconds per completed request, worker wall-time service occupancy, host CPU/RAM sample statistics and CUDA allocator peak if available. CPU process time is not power or energy. Worker service occupancy does not represent GPU utilization. GPU and host samples describe the host or physical device, not one worker; GPU allocations are PyTorch process allocations. Ratios are calculated only between confirmed grid results; missing values stay missing. Short trials and coarse timers can be noisy.

Outputs: scale.json includes configuration, gates and every trial; grid.csv aggregates exploration; capacity.csv and report.md distinguish exploratory and independently confirmed rates. The runs directory contains raw requests, batches and resource samples. Mock service is scheduler simulation, not real model or GPU performance. The real torch backend runs the synthetic model; workers share a device rather than representing multiple GPU replicas.

## Profiling

Storage profiling uses Python cProfile on repeated sequential or seeded random buffered record access. Include the overhead in the reported profiled time; inspect cumulative and self time to identify code paths. OS cache, filesystem and read-ahead effects are uncontrolled; do not infer physical disk speed. Outputs: profile.json, profile.txt, functions.csv and storage.prof (raw local profile).

PyTorch profiler runs a small FP32 training or inference diagnostic after warmup, recording operator shapes, memory and CPU activity plus CUDA activity on a CUDA device. Outputs: operators.csv, operators.txt, trace.json (Chrome trace format), profile.json. Treat these as diagnostics, not benchmark measurements. Use short steps to limit trace size; open trace.json in a local trace viewer. CPU/CUDA integrations require a compatible PyTorch installation and actual supported device.

## Reproducibility and limits

Use fresh output directories, record software/driver/hardware, and repeat experiments under a stable background load. Extend trial duration and repeat count before drawing conclusions. On a GTX 1650 start with one or two workers and small batches. No multi-node capacity, remote HTTP load, energy or CUDA kernel speedup claim is made by the included local demonstration.
