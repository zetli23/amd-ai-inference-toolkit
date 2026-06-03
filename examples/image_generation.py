#!/usr/bin/env python3
"""Image Generation Example — AMD AI Toolkit.

Generate images using Stable Diffusion on AMD GPU.

Usage:
    python image_generation.py
    python image_generation.py --model stabilityai/stable-diffusion-xl-base-1.0
"""

import argparse
import sys
sys.path.insert(0, "..")


def main():
    parser = argparse.ArgumentParser(description="Image Generation on AMD GPU")
    parser.add_argument("--model", default="stabilityai/stable-diffusion-xl-base-1.0")
    parser.add_argument("--prompt", default="A futuristic AMD data center with glowing GPU racks")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--output", default="output.png")
    args = parser.parse_args()

    print(f"🎨 Image Generation with AMD GPU")
    print(f"  Model: {args.model}")
    print(f"  Prompt: {args.prompt}")
    print(f"  Size: {args.width}x{args.height}")
    print(f"  Steps: {args.steps}")

    try:
        import torch
        from diffusers import StableDiffusionXLPipeline

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32

        print(f"\nLoading model to {device}...")
        pipe = StableDiffusionXLPipeline.from_pretrained(
            args.model, torch_dtype=dtype, variant="fp16"
        ).to(device)

        # ROCm optimization
        if torch.cuda.is_available():
            pipe.enable_attention_slicing()
            print("✅ Attention slicing enabled (memory optimization)")

        print(f"\nGenerating image...")
        import time
        start = time.time()

        image = pipe(
            prompt=args.prompt,
            width=args.width,
            height=args.height,
            num_inference_steps=args.steps,
        ).images[0]

        elapsed = time.time() - start
        image.save(args.output)

        print(f"\n✅ Image saved to {args.output}")
        print(f"  Generation time: {elapsed:.1f}s")

    except ImportError as e:
        print(f"\n❌ Missing dependency: {e}")
        print("  Install: pip install diffusers transformers accelerate")


if __name__ == "__main__":
    main()
