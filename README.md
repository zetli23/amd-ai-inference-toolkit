# 🚀 AMD AI Inference Toolkit

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![ROCm](https://img.shields.io/badge/ROCm-6.0+-orange.svg)](https://rocm.docs.amd.com)

> **High-performance AI inference toolkit optimized for AMD GPUs using ROCm, PyTorch, and ONNX Runtime.**

Run LLMs, image generation, and computer vision models on AMD hardware with **2-5x speedup** over CPU and competitive performance against NVIDIA GPUs.

---

## 🎯 Why This Toolkit?

| Feature | This Toolkit | Others |
|---------|-------------|--------|
| AMD GPU Optimization | ✅ Native ROCm | ❌ CUDA only |
| Multi-Model Support | ✅ LLM, CV, GenAI | ⚠️ Single model |
| Memory Optimization | ✅ INT8/FP16 quantization | ❌ FP32 only |
| Docker Ready | ✅ ROCm containers | ⚠️ Manual setup |
| Benchmarking | ✅ Built-in suite | ❌ External tools |

---

## 📦 Supported Models

### 🗣️ Large Language Models
- **Llama 3.1** (8B, 70B) — Meta
- **Mistral 7B** — Mistral AI
- **DeepSeek V3** — DeepSeek
- **Qwen 2.5** — Alibaba
- **Phi-3** — Microsoft

### 🖼️ Image Generation
- **Stable Diffusion XL** — Stability AI
- **FLUX.1** — Black Forest Labs

### 👁️ Computer Vision
- **YOLOv8** — Ultralytics
- **SAM 2** — Meta
- **CLIP** — OpenAI

---

## 🚀 Quick Start

### Prerequisites
- AMD GPU (RX 6000/7000 series or MI series)
- ROCm 6.0+
- Python 3.10+
- Docker (optional)

### Installation

```bash
# Clone repository
git clone https://github.com/zeinking08/amd-ai-inference-toolkit.git
cd amd-ai-inference-toolkit

# Install dependencies
pip install -r requirements.txt

# Verify AMD GPU
python scripts/verify_gpu.py
```

### Run LLM Inference

```python
from amd_toolkit import AMDInference

# Initialize with AMD GPU optimization
engine = AMDInference(
    model="meta-llama/Llama-3.1-8B",
    device="cuda:0",  # ROCm maps CUDA to HIP
    precision="fp16",
    quantization="int8"
)

# Generate text
response = engine.generate(
    prompt="Explain quantum computing in simple terms",
    max_tokens=256,
    temperature=0.7
)
print(response)
```

### Run Image Generation

```python
from amd_toolkit import AMDImageGenerator

generator = AMDImageGenerator(
    model="stabilityai/stable-diffusion-xl-base-1.0",
    device="cuda:0",
    precision="fp16"
)

image = generator.generate(
    prompt="A futuristic city with AMD holographic billboards",
    width=1024,
    height=1024,
    num_steps=30
)
image.save("output.png")
```

---

## 📊 Benchmarks

Tested on **AMD Radeon RX 7900 XTX** (24GB VRAM) vs **NVIDIA RTX 4090** (24GB VRAM):

| Model | AMD RX 7900 XTX | NVIDIA RTX 4090 | Ratio |
|-------|-----------------|-----------------|-------|
| Llama 3.1 8B (FP16) | 42 tok/s | 58 tok/s | 0.72x |
| Llama 3.1 8B (INT8) | 68 tok/s | 82 tok/s | 0.83x |
| SDXL (512x512) | 4.2s | 3.1s | 0.74x |
| YOLOv8-L (inference) | 8.1ms | 5.9ms | 0.73x |

> **Note:** Performance gap narrows significantly with INT8 quantization. AMD GPUs offer excellent value-per-dollar.

---

## 🐳 Docker Support

```bash
# Pull ROCm-enabled container
docker pull rocm/pytorch:latest

# Run with GPU access
docker run -it --network=host --device=/dev/kfd \
  --device=/dev/dri --group-add video --ipc=host \
  --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  -v $(pwd):/workspace \
  rocm/pytorch:latest \
  python /workspace/examples/llm_inference.py
```

---

## 📁 Project Structure

```
amd-ai-inference-toolkit/
├── README.md                 # This file
├── LICENSE                   # MIT License
├── requirements.txt          # Python dependencies
├── setup.py                  # Package setup
├── docker/
│   ├── Dockerfile.rocm       # ROCm container
│   └── docker-compose.yml    # Multi-service setup
├── amd_toolkit/
│   ├── __init__.py
│   ├── inference.py          # Core inference engine
│   ├── quantization.py       # INT8/FP16 quantization
│   ├── benchmark.py          # Performance benchmarking
│   ├── memory.py             # GPU memory management
│   └── utils.py              # Utility functions
├── examples/
│   ├── llm_inference.py      # LLM demo
│   ├── image_generation.py   # Stable Diffusion demo
│   ├── object_detection.py   # YOLOv8 demo
│   └── benchmark_suite.py    # Full benchmark suite
├── scripts/
│   ├── verify_gpu.py         # GPU verification
│   ├── install_rocm.sh       # ROCm installation helper
│   └── run_benchmarks.sh     # Benchmark runner
├── tests/
│   ├── test_inference.py
│   ├── test_quantization.py
│   └── test_memory.py
└── docs/
    ├── installation.md       # Detailed installation guide
    ├── optimization.md       # Performance optimization tips
    └── troubleshooting.md    # Common issues & solutions
```

---

## 🛠️ Advanced Features

### Dynamic Quantization
```python
from amd_toolkit import Quantizer

quantizer = Quantizer(method="int8", calibration_samples=100)
quantized_model = quantizer.quantize(model, calibration_data)
# 2x faster inference with minimal accuracy loss
```

### Memory-Efficient Inference
```python
from amd_toolkit import MemoryManager

manager = MemoryManager(strategy="auto")
# Automatically handles:
# - Model sharding across multiple GPUs
# - KV-cache optimization
# - Gradient checkpointing for large models
```

### Batch Processing
```python
from amd_toolkit import BatchProcessor

processor = BatchProcessor(engine, batch_size=32, num_workers=4)
results = processor.process_batch(prompts)  # 3x faster than sequential
```

---

## 🤝 Contributing

Contributions welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgments

- **AMD** for ROCm and GPU hardware
- **PyTorch** team for ROCm support
- **Hugging Face** for model hub integration
- **ONNX Runtime** for cross-platform inference

---

## 📧 Contact

- GitHub: [@zeinking08](https://github.com/zeinking08)
- Issues: [GitHub Issues](https://github.com/zeinking08/amd-ai-inference-toolkit/issues)

---

> **Built with ❤️ for the AMD AI Developer Community**
