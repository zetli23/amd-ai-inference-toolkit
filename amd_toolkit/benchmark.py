"""Benchmark suite for AMD GPU inference performance."""

import time
import json
import logging
from typing import List, Dict, Optional, Callable
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkResult:
    """Single benchmark result."""
    name: str
    latency_ms: float
    throughput: float
    unit: str
    gpu_memory_mb: float
    iterations: int
    metadata: Dict = field(default_factory=dict)


class BenchmarkSuite:
    """Comprehensive benchmark suite for AMD GPU inference.

    Benchmarks latency, throughput, memory usage, and compares
    different precision/quantization settings.

    Example:
        >>> suite = BenchmarkSuite()
        >>> results = suite.run_all(engine, prompts)
        >>> suite.print_report(results)
        >>> suite.export_json(results, "benchmark_results.json")
    """

    def __init__(self, warmup_iterations: int = 3, benchmark_iterations: int = 10):
        self.warmup = warmup_iterations
        self.iterations = benchmark_iterations

    def benchmark_latency(
        self, func: Callable, name: str = "latency", **kwargs
    ) -> BenchmarkResult:
        """Benchmark single-request latency."""
        logger.info(f"Benchmarking: {name} ({self.iterations} iterations)")

        # Warmup
        for _ in range(self.warmup):
            func(**kwargs)

        # Benchmark
        latencies = []
        for i in range(self.iterations):
            start = time.perf_counter()
            result = func(**kwargs)
            elapsed = (time.perf_counter() - start) * 1000
            latencies.append(elapsed)

        avg_latency = sum(latencies) / len(latencies)
        p50 = sorted(latencies)[len(latencies) // 2]
        p95 = sorted(latencies)[int(len(latencies) * 0.95)]
        p99 = sorted(latencies)[int(len(latencies) * 0.99)]

        import torch
        mem = torch.cuda.memory_allocated() / 1e6 if torch.cuda.is_available() else 0

        return BenchmarkResult(
            name=name,
            latency_ms=round(avg_latency, 2),
            throughput=round(1000 / avg_latency, 1),
            unit="req/s",
            gpu_memory_mb=round(mem, 1),
            iterations=self.iterations,
            metadata={
                "p50_ms": round(p50, 2),
                "p95_ms": round(p95, 2),
                "p99_ms": round(p99, 2),
                "min_ms": round(min(latencies), 2),
                "max_ms": round(max(latencies), 2),
            },
        )

    def benchmark_throughput(
        self, func: Callable, batch_sizes: List[int] = None, **kwargs
    ) -> List[BenchmarkResult]:
        """Benchmark throughput at different batch sizes."""
        if batch_sizes is None:
            batch_sizes = [1, 2, 4, 8, 16, 32]

        results = []
        for bs in batch_sizes:
            try:
                result = self.benchmark_latency(
                    func, name=f"batch_{bs}", batch_size=bs, **kwargs
                )
                results.append(result)
            except Exception as e:
                logger.warning(f"Batch size {bs} failed: {e}")
                break

        return results

    def compare_precision(
        self, engine, prompt: str, precisions: List[str] = None
    ) -> Dict[str, BenchmarkResult]:
        """Compare inference speed across precision settings."""
        if precisions is None:
            precisions = ["fp32", "fp16", "int8"]

        results = {}
        for prec in precisions:
            try:
                engine.config.precision = prec
                engine._model = None  # Force reload
                result = self.benchmark_latency(
                    engine.generate, name=f"precision_{prec}", prompt=prompt, max_tokens=64
                )
                results[prec] = result
            except Exception as e:
                logger.warning(f"Precision {prec} failed: {e}")

        return results

    def print_report(self, results):
        """Print formatted benchmark report."""
        print("\n" + "=" * 60)
        print("📊 AMD GPU BENCHMARK REPORT")
        print("=" * 60)

        if isinstance(results, list):
            for r in results:
                print(f"\n  {r.name}:")
                print(f"    Latency: {r.latency_ms}ms")
                print(f"    Throughput: {r.throughput} {r.unit}")
                print(f"    GPU Memory: {r.gpu_memory_mb}MB")
        elif isinstance(results, dict):
            for name, r in results.items():
                print(f"\n  {name}:")
                print(f"    Latency: {r.latency_ms}ms")
                print(f"    Throughput: {r.throughput} {r.unit}")
                if r.metadata:
                    for k, v in r.metadata.items():
                        print(f"    {k}: {v}")

        print("\n" + "=" * 60)

    def export_json(self, results, filepath: str):
        """Export results to JSON."""
        data = []
        items = results if isinstance(results, list) else results.values()
        for r in items:
            data.append({
                "name": r.name,
                "latency_ms": r.latency_ms,
                "throughput": r.throughput,
                "unit": r.unit,
                "gpu_memory_mb": r.gpu_memory_mb,
                "iterations": r.iterations,
                "metadata": r.metadata,
            })

        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(f"Results exported to {filepath}")
