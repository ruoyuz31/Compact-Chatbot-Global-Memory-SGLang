#!/bin/bash

################################################################################
# CUDA 12.8 Update Script
# 
# This script installs or upgrades CUDA to version 12.8
# Usage: ./update_cuda.sh
################################################################################

set -e  # Exit on error

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

REQUIRED_CUDA_VERSION="12.8"
CUDA_INSTALL_PATH="/usr/local/cuda-12.8"

################################################################################
# Helper Functions
################################################################################

print_header() {
    echo -e "\n${BLUE}=========================================="
    echo -e "$1"
    echo -e "==========================================${NC}\n"
}

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

version_ge() {
    [ "$(printf '%s\n' "$2" "$1" | sort -V | head -n1)" = "$2" ]
}

check_cuda_version() {
    if ! command -v nvcc &> /dev/null; then
        print_warning "CUDA not found on this system"
        return 1
    fi
    
    local nvcc_version=$(nvcc --version | awk '/release/ {print $6}' | sed 's/,//')
    echo "$nvcc_version"
}

check_gpu_support() {
    print_header "Checking GPU Support"
    
    if ! command -v nvidia-smi &> /dev/null; then
        print_error "nvidia-smi not found. No NVIDIA GPU detected!"
        return 1
    fi
    
    local gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
    local driver_version=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1)
    
    echo "GPU: $gpu_name"
    echo "NVIDIA Driver: $driver_version"
    
    print_success "GPU detected"
    return 0
}

install_cuda_toolkit() {
    print_header "Installing CUDA Toolkit 12.8"
    
    if ! command -v apt-get &> /dev/null; then
        print_error "apt-get not found. This script requires a Debian/Ubuntu system."
        echo "Please install CUDA 12.8 manually from: https://developer.nvidia.com/cuda-downloads"
        return 1
    fi
    
    echo "Updating package manager..."
    if [ "$(id -u)" -eq 0 ]; then
        apt-get update
        apt-get install -y cuda-toolkit-12-8
    else
        print_warning "sudo required for system package installation"
        sudo apt-get update
        sudo apt-get install -y cuda-toolkit-12-8
    fi
    
    print_success "CUDA 12.8 toolkit installed"
    return 0
}

configure_environment() {
    print_header "Configuring Environment Variables"
    
    # Check if CUDA installation exists
    if [ ! -x "${CUDA_INSTALL_PATH}/bin/nvcc" ]; then
        print_error "CUDA nvcc not found at ${CUDA_INSTALL_PATH}/bin/nvcc"
        return 1
    fi
    
    # Set PATH and LD_LIBRARY_PATH temporarily
    export PATH="${CUDA_INSTALL_PATH}/bin:$PATH"
    export LD_LIBRARY_PATH="${CUDA_INSTALL_PATH}/lib64:$LD_LIBRARY_PATH"
    
    print_success "Environment variables configured (temporary)"
    echo "To make permanent, add to ~/.bashrc or ~/.zshrc:"
    echo "  export PATH=${CUDA_INSTALL_PATH}/bin:\$PATH"
    echo "  export LD_LIBRARY_PATH=${CUDA_INSTALL_PATH}/lib64:\$LD_LIBRARY_PATH"
    
    return 0
}

verify_installation() {
    print_header "Verifying CUDA Installation"
    
    local current_version=$(check_cuda_version)
    
    if [ -z "$current_version" ]; then
        print_error "CUDA verification failed"
        return 1
    fi
    
    echo "Installed CUDA Version: $current_version"
    
    if version_ge "$current_version" "$REQUIRED_CUDA_VERSION"; then
        print_success "CUDA $current_version meets requirement (≥ $REQUIRED_CUDA_VERSION)"
        return 0
    else
        print_error "CUDA version $current_version is older than $REQUIRED_CUDA_VERSION"
        return 1
    fi
}

################################################################################
# Main Execution
################################################################################

main() {
    echo -e "${BLUE}"
    echo "╔════════════════════════════════════════╗"
    echo "║   CUDA 12.8 Update Script             ║"
    echo "║   Install or Upgrade to CUDA 12.8     ║"
    echo "╚════════════════════════════════════════╝"
    echo -e "${NC}"
    
    # Check GPU support
    if ! check_gpu_support; then
        exit 1
    fi
    
    # Skip version check - proceed directly to installation
    print_header "Proceeding with CUDA Installation"
    echo "Installing CUDA Toolkit 12.8..."
    
    # Install CUDA
    if ! install_cuda_toolkit; then
        echo ""
        print_error "CUDA installation failed!"
        echo "Please try manually installing CUDA 12.8 from:"
        echo "  https://developer.nvidia.com/cuda-downloads"
        exit 1
    fi
    
    # Configure environment
    if ! configure_environment; then
        print_warning "Environment configuration failed"
        echo "You may need to manually configure PATH and LD_LIBRARY_PATH"
    fi
    
    # Verify installation
    echo ""
    if verify_installation; then
        print_header "Update Complete! 🎉"
        echo ""
        echo "CUDA 12.8 has been successfully installed/upgraded."
        echo ""
        echo "Next steps:"
        echo "  1. Activate environment variables (add to ~/.bashrc or ~/.zshrc):"
        echo "     export PATH=${CUDA_INSTALL_PATH}/bin:\$PATH"
        echo "     export LD_LIBRARY_PATH=${CUDA_INSTALL_PATH}/lib64:\$LD_LIBRARY_PATH"
        echo ""
        echo "  2. Restart your terminal or run:"
        echo "     source ~/.bashrc"
        echo ""
        echo "  3. Re-run the main setup script:"
        echo "     ./setup.sh"
        echo ""
        exit 0
    else
        print_header "Verification Failed ✗"
        echo ""
        print_error "CUDA installation could not be verified"
        echo ""
        echo "Troubleshooting:"
        echo "  1. Check if CUDA is installed:"
        echo "     which nvcc"
        echo ""
        echo "  2. Check CUDA version:"
        echo "     nvcc --version"
        echo ""
        echo "  3. Verify installation path:"
        echo "     ls -la ${CUDA_INSTALL_PATH}/bin/nvcc"
        echo ""
        exit 1
    fi
}

# Run main function
main
