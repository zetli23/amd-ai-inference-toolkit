#!/usr/bin/env python3
"""Verify AMD GPU and ROCm installation."""

import sys
sys.path.insert(0, "..")
from amd_toolkit.utils import print_system_info, check_rocm, check_pytorch_rocm


def main():
    print_system_info()

    rocm = check_rocm()
    pytorch = check_pytorch_rocm()

    if not rocm["installed"]:
        print("❌ ROCm not installed!")
        print("  Install guide: https://rocm.docs.amd.com/projects/install-on-linux/en/latest/")
        print("  Quick install: sudo apt install rocm-hip-runtime")
        sys.exit(1)

    if not pytorch["available"]:
        print("❌ PyTorch GPU support not available!")
        print("  Install: pip install torch --index-url https://download.pytorch.org/whl/rocm6.0")
        sys.exit(1)

    print("✅ All checks passed! Ready for AMD GPU inference.")
    sys.exit(0)


if __name__ == "__main__":
    main()
