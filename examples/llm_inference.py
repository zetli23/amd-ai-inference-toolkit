#!/usr/bin/env python3
"""LLM Inference Example — AMD AI Toolkit.

Run a large language model on AMD GPU with optimized inference.

Usage:
    python llm_inference.py
    python llm_inference.py --model meta-llama/Llama-3.1-8B --precision fp16
"""

import argparse
import sys
sys.path.insert(0, "..")

from amd_toolkit import AMDInference


def main():
    parser = argparse.ArgumentParser(description="LLM Inference on AMD GPU")
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B", help="Model name or path")
    parser.add_argument("--precision", default="fp16", choices=["fp32", "fp16", "int8"])
    parser.add_argument("--device", default="cuda:0", help="GPU device")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args()

    print(f"🚀 Initializing AMD Inference Engine...")
    engine = AMDInference(
        model_name=args.model,
        device=args.device,
        precision=args.precision,
    )

    # Example prompts
    prompts = [
        "Explain quantum computing in simple terms:",
        "Write a Python function to sort a list:",
        "What are the benefits of AMD GPUs for AI?",
        "Describe the ROCm ecosystem:",
    ]

    print(f"\n📝 Running {len(prompts)} prompts...\n")

    for i, prompt in enumerate(prompts, 1):
        print(f"--- Prompt {i} ---")
        print(f"Input: {prompt}")

        result = engine.generate(
            prompt=prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
        )

        print(f"Output: {result.output}")
        print(f"Latency: {result.latency_ms:.1f}ms | Speed: {result.tokens_per_second} tok/s")
        print(f"Memory: {result.memory_used_mb:.0f}MB")
        print()


if __name__ == "__main__":
    main()
