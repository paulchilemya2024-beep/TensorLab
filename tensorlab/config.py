from dataclasses import dataclass

PRECISIONS = ("fp32", "amp-fp16", "amp-bf16")

@dataclass(frozen=True)
class BenchmarkConfig:
    workload: str = "inference"
    device: str = "auto"
    batch_size: int = 32
    warmup: int = 5
    steps: int = 30
    seed: int = 42
    threads: int = 4
    sample_interval: float = 1.0
    precision: str = "fp32"

    def __post_init__(self):
        if self.workload not in ("training", "inference"):
            raise ValueError("workload must be training or inference")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be auto, cpu or cuda")
        if self.precision not in PRECISIONS:
            raise ValueError("unsupported precision")
        if self.device == "cpu" and self.precision == "amp-fp16":
            raise ValueError("amp-fp16 requires CUDA; use amp-bf16 for CPU")
        if min(self.batch_size, self.steps, self.threads) < 1 or self.warmup < 0:
            raise ValueError("batch size, steps and threads must be positive; warmup cannot be negative")
        if not 0.2 <= self.sample_interval <= 60:
            raise ValueError("sample interval must be between 0.2 and 60 seconds")

