"""Utility functions for AMD AI Inference Toolkit."""

import os
import sys
import platform
import subprocess
import logging

logger = logging.getLogger(__name__)


def check_rocm() -> dict:
    """Check ROCm installation status."""
    info = {"installed": False, "version": None, "devices": []}

    # Check rocm-smi
    try:
        result = subprocess.run(
            ["rocm-smi", "--showproductname"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            info["installed"] = True
            for line in result.stdout.strip().split("\n"):
                if "Card" in line and ":" in line:
                    info["devices"].append(line.split(":")[-1].strip())
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Check ROCm version
    version_file = "/opt/rocm/.info/version"
    if os.path.exists(version_file):
        with open(version_file) as f:
            info["version"] = f.read().strip()

    return info


def check_pytorch_rocm() -> dict:
    """Check PyTorch ROCm support."""
    info = {"available": False, "version": None, "hip_version": None}

    try:
        import torch
        info["available"] = torch.cuda.is_available()
        info["version"] = torch.__version__
        if hasattr(torch.version, "hip"):
            info["hip_version"] = torch.version.hip
    except ImportError:
        pass

    return info


def get_system_info() -> dict:
    """Get comprehensive system information."""
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "rocm": check_rocm(),
        "pytorch": check_pytorch_rocm(),
        "gpu_count": _get_gpu_count(),
    }


def _get_gpu_count() -> int:
    """Get number of available GPUs."""
    try:
        import torch
        return torch.cuda.device_count() if torch.cuda.is_available() else 0
    except ImportError:
        return 0


def print_system_info():
    """Print formatted system information."""
    info = get_system_info()

    print("\n🔍 AMD AI Toolkit — System Information")
    print("=" * 50)
    print(f"  Platform: {info['platform']}")
    print(f"  Python: {info['python']}")
    print(f"  ROCm: {'✅ ' + info['rocm']['version'] if info['rocm']['installed'] else '❌ Not installed'}")
    print(f"  PyTorch: {info['pytorch']['version'] or 'Not installed'}")
    print(f"  HIP: {info['pytorch']['hip_version'] or 'N/A'}")
    print(f"  GPUs: {info['gpu_count']}")
    print("=" * 50)

    if info["rocm"]["devices"]:
        print("\n  GPU Devices:")
        for i, dev in enumerate(info["rocm"]["devices"]):
            print(f"    [{i}] {dev}")
    print()
