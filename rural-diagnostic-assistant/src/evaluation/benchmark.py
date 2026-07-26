import time
import torch
import numpy as np


class PerformanceBenchmark:
    def __init__(self, engine):
        self.engine = engine

    def inference_time(self, sample_input, num_runs: int = 10) -> dict:
        if num_runs < 3:
            raise ValueError("Need at least 3 runs for meaningful stats")
        times = []
        for _ in range(num_runs):
            start = time.perf_counter()
            self.engine.analyze(sample_input)
            elapsed = time.perf_counter() - start
            times.append(elapsed)

        return {
            "mean_ms": round(np.mean(times) * 1000, 2),
            "std_ms": round(np.std(times) * 1000, 2),
            "min_ms": round(np.min(times) * 1000, 2),
            "max_ms": round(np.max(times) * 1000, 2),
            "p95_ms": round(np.percentile(times, 95) * 1000, 2),
            "num_runs": num_runs,
        }

    def memory_usage(self) -> dict:
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            return {"cuda_allocated_gb": round(allocated, 2), "cuda_reserved_gb": round(reserved, 2)}
        return {"cuda_allocated_gb": 0, "cuda_reserved_gb": 0}

    def model_size(self, model) -> dict:
        param_size = sum(p.numel() * p.element_size() for p in model.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
        total_mb = (param_size + buffer_size) / 1024**2
        return {
            "param_size_mb": round(param_size / 1024**2, 2),
            "buffer_size_mb": round(buffer_size / 1024**2, 2),
            "total_mb": round(total_mb, 2),
        }
