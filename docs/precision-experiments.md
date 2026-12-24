# Precision experiment protocol

Compare FP32 against AMP-FP16 on CUDA (the default), or AMP-BF16 on CPU. AMP uses autocast: inputs and master weights remain FP32, and eligible operations use the requested lower precision. CUDA FP16 training uses dynamic gradient scaling. Native CUDA BF16 is checked, not assumed.

Each batch size gets independent fresh, identically seeded models and fixed input tensors. The two modes alternate order across repeats. Report median per-pair throughput and p95 ratios, and median memory savings. A failed or invalid run is excluded; report its error and count incomplete pairs. A result is invalid if the final loss/output or parameters are nonfinite, or any measured training optimizer update was skipped. These checks are not numerical equivalence or convergence tests. They do not guarantee finite intermediate values throughout all iterations.

Peak allocated CUDA memory is process-local PyTorch allocator memory; reserved memory is separately exported. Cross-run allocator cache is cleared before allocation. GPU telemetry describes all visible physical devices. Sampling overhead, thermal state, CPU contention and batch synchronization affect measurements. The experiment does not claim maximum asynchronous throughput.

Source: PyTorch AMP documentation, https://docs.pytorch.org/docs/stable/amp.html and https://docs.pytorch.org/docs/stable/notes/amp_examples.html.

