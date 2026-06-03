#!/usr/bin/env python3
"""Benchmark Suite Example — AMD AI Toolkit.

Run comprehensive benchmarks on AMD GPU.

Usage:
    python benchmark_suite.py
    python benchmark_suite.py --model meta-llama/Llama-3.1-8B --export results.json
"""

import argparse
import sys
sys.path.insert(0, "..")

from amd_toolkit import AMDInference, BenchmarkSuite


def main():
    parser = argparse.ArgumentParser(description="AMD GPU Benchmark Suite")
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--export", default="benchmark_results.json")
    args = parser.parse_args()

    print("📊 AMD AI Toolkit — Benchmark Suite")
    print("=" * 50)

    # Initialize engine
    engine = AMDInference(model_name=args.model)
    engine.load_model()

    # Initialize benchmark suite
    suite = BenchmarkSuite(
        warmup_iterations=args.warmup,
        benchmark_iterations=args.iterations,
    )

    # Run latency benchmark
    print("\n🔹 Latency Benchmark")
    latency_result = suite.benchmark_latency(
        engine.generate,
        name="single_request",
        prompt="Hello, how are you?",
        max_tokens=64,
    )
    suite.print_report([latency_result])

    # Run precision comparison
    print("\n🔹 Precision Comparison")
    precision_results = suite.compare_precision(
        engine,
        prompt="Explain AMD ROCm in one paragraph:",
        precisions=["fp32", "fp16"],
    )
    suite.print_report(precision_results)

    # Export results
    all_results = [latency_result] + list(precision_results.values())
    suite.export_json(all_results, args.export)
    print(f"\n✅ Results exported to {args.export}")


if __name__ == "__main__":
    main()
