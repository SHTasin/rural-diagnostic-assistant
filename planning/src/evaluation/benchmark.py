import time
import psutil
import torch


class PerformanceBenchmark:
    def __init__(self, engine):
        self.engine = engine

    def measure_inference_time(self, sample_input, num_runs: int = 10) -> dict:
        times = []
        for _ in range(num_runs):
            start = time.perf_counter()
            self.engine.analyze(sample_input)
            times.append(time.perf_counter() - start)

        return {
            "mean_ms": np.mean(times) * 1000,
            "std_ms": np.std(times) * 1000,
            "min_ms": min(times) * 1000,
            "max_ms": max(times) * 1000,
        }

    def measure_memory_usage(self) -> dict:
        process = psutil.Process()
        mem_info = process.memory_info()
        return {
            "rss_mb": mem_info.rss / 1024 / 1024,
            "vms_mb": mem_info.vms / 1024 / 1024,
        }

    def measure_cold_start(self, model_path: str) -> float:
        start = time.perf_counter()
        from src.inference.engine import DiagnosticEngine
        DiagnosticEngine(model_path)
        return time.perf_counter() - start
