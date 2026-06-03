# Installation Guide

## System Requirements

- **OS**: Ubuntu 22.04+ / Fedora 38+
- **GPU**: AMD Radeon RX 6000+ or Instinct MI series
- **RAM**: 16GB+ recommended
- **Storage**: 50GB+ free space

## ROCm Installation

### Ubuntu/Debian
```bash
sudo apt update
sudo apt install rocm-hip-runtime rocm-dev
sudo usermod -aG video,render $USER
sudo reboot
```

### Quick Install Script
```bash
sudo bash scripts/install_rocm.sh
```

## Python Setup

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install PyTorch with ROCm
pip install torch --index-url https://download.pytorch.org/whl/rocm6.0

# Install toolkit
pip install -e .
```

## Verify Installation

```bash
python scripts/verify_gpu.py
```

Expected output:
```
✅ ROCm: 6.0.x
✅ PyTorch: 2.x.x+rocm6.0
✅ GPU: AMD Radeon RX 7900 XTX (24.0 GB)
✅ All checks passed!
```

## Docker

```bash
docker build -f docker/Dockerfile.rocm -t amd-toolkit .
docker run --device=/dev/kfd --device=/dev/dri --group-add video amd-toolkit
```
