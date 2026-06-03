# Troubleshooting Guide

## Common Issues

### 1. "No GPU detected"
**Cause**: ROCm not installed or GPU not recognized.

**Solution**:
```bash
# Check ROCm installation
rocm-smi

# Check GPU detection
ls /dev/kfd /dev/dri

# Reinstall if needed
sudo apt install --reinstall rocm-hip-runtime
```

### 2. "CUDA out of memory"
**Cause**: Model too large for GPU memory.

**Solution**:
```python
# Use quantization
engine = AMDInference(model="model", quantization="int8")

# Or enable CPU offloading
engine = AMDInference(model="model", device="cpu")
```

### 3. "torch.compile failed"
**Cause**: ROCm version compatibility.

**Solution**:
```python
# Disable compilation
engine = AMDInference(model="model", compile_model=False)
```

### 4. Slow inference on AMD GPU
**Cause**: Missing ROCm optimizations.

**Solution**:
```bash
# Set environment variable
export HSA_OVERRIDE_GFX_VERSION=11.0.0

# Enable attention slicing
pipe.enable_attention_slicing()
```

### 5. Import errors
**Cause**: Missing dependencies.

**Solution**:
```bash
pip install -e ".[image,quantization]"
```

## Getting Help

- GitHub Issues: [Report a bug](https://github.com/zeinking08/amd-ai-inference-toolkit/issues)
- Documentation: [Full docs](docs/)
