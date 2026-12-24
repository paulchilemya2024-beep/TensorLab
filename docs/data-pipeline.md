# v0.3: Data pipeline and storage protocol

- Fixed-width synthetic image bytes (3 x 32 x 32 uint8, deterministic seed) plus index-derived labels, converted to FP32 on CPU. No external dataset or task accuracy claim. The v0.2 device-resident benchmark stays separate.
- Dataset creation records a SHA256 and performs flush/fsync. Generation throughput includes random generation, hashing and write overhead. Verification reads the whole dataset and warms cache; size validation alone is used before timed experiments.
- Buffered storage experiment alternates sequential and shuffled reads of identical prefix records. OS cache is not flushed. Results are application-level buffered file read rates, not raw SSD bandwidth or cold-cache performance.
- RAM source reads the byte file before timing; disk source performs on-demand buffered reads per record. Separate dataset and iterator startup costs are recorded. RAM with spawned workers can replicate bytes; start with a modest dataset.
- Worker sweep uses Windows-compatible spawn and per-process disk handles. Prefetch applies only when workers > 0. Pinning is restricted to CUDA; copied batches use non-blocking transfer when pinned, followed by synchronization.
- Load measures wait in next(iterator), not all work performed by workers. Synchronized transfer and compute phases are wall timings; workers may load in the background while GPU compute runs. CPU transfers are recorded as zero. Percentages use full measured window and leave Python overhead unassigned. No overlapping GPU transfer/compute or raw CUDA kernel timing claim.
- Every configuration uses fixed seed, same workload and batch size; full batches without wraparound. Warmup is excluded. Fresh model and loader per trial. Trial order is reversed on alternating repeats.
- Sweep reports median valid trials with explicit failed/invalid attempts. Final values and parameters are checked for finiteness; this is not a model quality evaluation.
- PyTorch DataLoader reference: https://docs.pytorch.org/docs/stable/data.html ; CUDA semantics: https://docs.pytorch.org/docs/stable/notes/cuda.html .

