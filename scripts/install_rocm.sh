#!/bin/bash
# ROCm Installation Helper for Ubuntu/Debian
# Usage: sudo bash install_rocm.sh

set -e

echo "🔧 AMD ROCm Installation Helper"
echo "================================"

# Check if running as root
if [ "$EUID" -ne 0 ]; then
    echo "❌ Please run as root: sudo bash install_rocm.sh"
    exit 1
fi

# Check Ubuntu version
echo "📋 Checking system..."
source /etc/os-release
echo "  OS: $PRETTY_NAME"
echo "  Kernel: $(uname -r)"

# Install prerequisites
echo "\n📦 Installing prerequisites..."
apt-get update
apt-get install -y wget gnupg2 software-properties-common

# Add ROCm repository
echo "\n🔑 Adding ROCm repository..."
wget -q -O - https://repo.radeon.com/rocm/rocm.gpg.key | apt-key add -
echo "deb [arch=amd64] https://repo.radeon.com/rocm/apt/6.0 jammy main" > /etc/apt/sources.list.d/rocm.list

# Install ROCm
echo "\n📥 Installing ROCm 6.0 (this may take a while)..."
apt-get update
apt-get install -y rocm-hip-runtime rocm-dev

# Add user to video group
echo "\n👤 Adding user to video group..."
usermod -aG video,render $SUDO_USER

# Set environment variables
echo "\n⚙️ Setting environment variables..."
cat >> /etc/profile.d/rocm.sh << 'EOF'
export PATH=$PATH:/opt/rocm/bin
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/opt/rocm/lib
EOF

echo "\n✅ ROCm installation complete!"
echo "  Please reboot your system: sudo reboot"
echo "  After reboot, verify: python3 verify_gpu.py"
