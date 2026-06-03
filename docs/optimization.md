# Performance Optimization Guide

## 1. Use FP16 Precision

```python
engine = AMDInference(model="model", precision="fp16")
# 2x faster than FP32 with minimal accuracy loss
```

## 2. Enable Quantization

```python
from amd_toolkit import Quantizer

quantizer = Quantizer(method="int8")
model = quantizer.quantize(model)
# 1.8x faster, 50% less memory
```

## 3. Use torch.compile

```python
model = torch.compile(model, mode="reduce-overhead")
# 10-30% speedup on ROCm
```

## 4. Enable Flash Attention

```python
# In your model config
model.config.use_flash_attention = True
```

## 5. Batch Processing

```python
# Process multiple requests simultaneously
results = engine.generate_batch(prompts, batch_size=8)
# Up to 3x throughput improvement
```

## 6. Memory Optimization

```python
from amd_toolkit import MemoryManager

manager = MemoryManager(strategy="auto")
manager.optimize_for_model(model_size_gb=14)
# Automatic memory configuration
```

## Benchmarking

```bash
python examples/benchmark_suite.py --export results.json
```
