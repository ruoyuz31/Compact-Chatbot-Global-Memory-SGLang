#!/bin/bash

################################################################################
# Qwen3-OmniRAG Project Setup Script
# 
# This script performs complete environment setup including:
# - Hardware requirements verification (GPU, Storage, RAM)
# - Git configuration
# - Python version verification
# - Jupyter notebook support
# - UV package manager installation
# - Virtual environment creation
# - SGLang and dependencies installation
################################################################################

set -e  # Exit on error

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
REQUIRED_PYTHON_VERSION="3.10"
REQUIRED_CUDA_VERSION="12.8"  # Minimum required version; >= 12.8 is acceptable
GIT_USERNAME="ruoyuz31"
GIT_EMAIL="ruoyuz95@gmail.com"
VENV_PATH=".venv"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Project Requirements
REQUIRED_GPU_VRAM_GB=22      # Minimum 22GB for SFT with QLoRA (L4 or better)
REQUIRED_STORAGE_GB=40      # Minimum 100GB for full project
REQUIRED_RAM_GB=16           # Minimum 16GB RAM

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

check_python_version() {
    local version=$(python3 --version 2>&1 | awk '{print $2}')
    local major=$(echo $version | cut -d. -f1)
    local minor=$(echo $version | cut -d. -f2)
    
    if [ "$major" -ge 3 ] && [ "$minor" -ge 10 ]; then
        print_success "Python $version detected (≥ 3.10 required)"
        return 0
    else
        print_error "Python $version detected, but Python 3.10+ is required"
        return 1
    fi
}

version_ge() {
    [ "$(printf '%s\n' "$2" "$1" | sort -V | head -n1)" = "$2" ]
}

set_export_in_file() {
    local file_path="$1"
    local var_name="$2"
    local var_value="$3"

    if [ ! -f "$file_path" ]; then
        return
    fi

    if grep -q "^export ${var_name}=" "$file_path"; then
        sed -i "s|^export ${var_name}=.*|export ${var_name}=\"${var_value}\"|" "$file_path"
    else
        echo "export ${var_name}=\"${var_value}\"" >> "$file_path"
    fi
}

configure_cuda_arch_fallback() {
    local fallback_arch="$1"

    export TORCH_CUDA_ARCH_LIST="$fallback_arch"
    print_warning "Applied fallback: TORCH_CUDA_ARCH_LIST=$fallback_arch"

    set_export_in_file "$PROJECT_ROOT/.venv/bin/activate" "TORCH_CUDA_ARCH_LIST" "$fallback_arch"
    set_export_in_file "$PROJECT_ROOT/activate_venv.sh" "TORCH_CUDA_ARCH_LIST" "$fallback_arch"
    print_success "Persisted TORCH_CUDA_ARCH_LIST in activation scripts"
}

get_cuda_path() {
    # Find CUDA installation directory
    if [ -x "/usr/local/cuda/bin/nvcc" ]; then
        echo "/usr/local/cuda"
    elif [ -x "/usr/local/cuda-12.8/bin/nvcc" ]; then
        echo "/usr/local/cuda-12.8"
    elif [ -x "/usr/local/cuda-12.9/bin/nvcc" ]; then
        echo "/usr/local/cuda-12.9"
    elif [ -x "/usr/local/cuda-13.0/bin/nvcc" ]; then
        echo "/usr/local/cuda-13.0"
    else
        # Try to find any CUDA installation
        find /usr/local -maxdepth 2 -name nvcc -type f 2>/dev/null | head -1 | xargs dirname | xargs dirname
    fi
}

attempt_cuda_upgrade() {
    if ! command -v apt-get &> /dev/null; then
        print_warning "apt-get not found; cannot auto-upgrade CUDA toolkit"
        return 1
    fi

    print_warning "Attempting to install CUDA Toolkit >= ${REQUIRED_CUDA_VERSION}..."
    print_warning "Trying cuda-toolkit-12-8 (you can manually install newer versions if needed)"
    
    local cuda_packages=("cuda-toolkit-12-8" "cuda-toolkit-12-9" "cuda-toolkit-13-0")
    
    for package in "${cuda_packages[@]}"; do
        if [ "$(id -u)" -eq 0 ]; then
            apt-get update && apt-get install -y "$package" 2>/dev/null && break
        else
            sudo apt-get update && sudo apt-get install -y "$package" 2>/dev/null && break
        fi
    done

    local cuda_path=$(get_cuda_path)
    if [ -n "$cuda_path" ] && [ -x "${cuda_path}/bin/nvcc" ]; then
        export PATH="${cuda_path}/bin:$PATH"
        hash -r
    fi

    command -v nvcc &> /dev/null
}

check_gpu() {
    print_header "Checking GPU Requirements"
    
    # Check if nvidia-smi is available
    if ! command -v nvidia-smi &> /dev/null; then
        print_error "nvidia-smi not found. No NVIDIA GPU detected!"
        print_warning "This project requires a GPU with at least ${REQUIRED_GPU_VRAM_GB}GB VRAM"
        return 1
    fi
    
    # Get GPU information
    local gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
    local gpu_memory=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1)
    local gpu_memory_gb=$((gpu_memory / 1024))
    
    echo "Detected GPU: $gpu_name"
    echo "GPU Memory: ${gpu_memory_gb}GB"
    
    # Check VRAM requirement
    if [ "$gpu_memory_gb" -ge "$REQUIRED_GPU_VRAM_GB" ]; then
        print_success "GPU VRAM: ${gpu_memory_gb}GB (≥ ${REQUIRED_GPU_VRAM_GB}GB required) ✓"
    else
        print_error "GPU VRAM: ${gpu_memory_gb}GB (< ${REQUIRED_GPU_VRAM_GB}GB required)"
        print_warning "Recommended: At least 22GB for SFT with QLoRA (L4, A100, or similar)"
        return 1
    fi
    
    # Check CUDA availability
    if python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
        local cuda_version=$(python3 -c "import torch; print(torch.version.cuda)" 2>/dev/null)
        print_success "CUDA is available (version: $cuda_version)"
    else
        print_warning "PyTorch CUDA not available (will be installed with dependencies)"
    fi
    
    return 0
}

check_storage() {
    print_header "Checking Storage Requirements"
    
    # Get available disk space in GB
    local available_space=$(df -BG "$PROJECT_ROOT" | tail -1 | awk '{print $4}' | sed 's/G//')
    
    echo "Available storage: ${available_space}GB"
    
    if [ "$available_space" -ge "$REQUIRED_STORAGE_GB" ]; then
        print_success "Storage: ${available_space}GB (≥ ${REQUIRED_STORAGE_GB}GB required) ✓"
        print_success "Recommended: 200GB for full project with checkpoints"
    else
        print_error "Storage: ${available_space}GB (< ${REQUIRED_STORAGE_GB}GB required)"
        print_warning "Minimum 100GB needed for model, dataset, and checkpoints"
        return 1
    fi
    
    return 0
}

check_ram() {
    print_header "Checking RAM Requirements"
    
    # Get total RAM in GB
    local total_ram=$(free -g | awk '/^Mem:/{print $2}')
    
    echo "Total RAM: ${total_ram}GB"
    
    if [ "$total_ram" -ge "$REQUIRED_RAM_GB" ]; then
        print_success "RAM: ${total_ram}GB (≥ ${REQUIRED_RAM_GB}GB required) ✓"
    else
        print_warning "RAM: ${total_ram}GB (< ${REQUIRED_RAM_GB}GB recommended)"
        print_warning "Recommended: 16-32GB RAM for optimal performance"
        echo "You may need to use streaming datasets to reduce memory usage"
    fi
    
    return 0
}

################################################################################
# Setup Steps
################################################################################

# Step 1: Git Configuration
setup_git() {
    print_header "Step 1: Configuring Git"
    
    git config --global user.name "$GIT_USERNAME"
    print_success "Git username set to: $GIT_USERNAME"
    
    git config --global user.email "$GIT_EMAIL"
    print_success "Git email set to: $GIT_EMAIL"
    
    echo -e "\nCurrent Git configuration:"
    echo "  Username: $(git config --global user.name)"
    echo "  Email: $(git config --global user.email)"
}

# Step 2: Python Environment Verification
setup_python() {
    print_header "Step 2: Verifying Python Environment"
    
    if ! command -v python3 &> /dev/null; then
        print_error "python3 is not installed!"
        exit 1
    fi
    
    check_python_version
    
    print_success "Python executable: $(which python3)"
}

# Step 3: UV Package Manager Installation
setup_uv() {
    print_header "Step 3: Installing UV Package Manager"
    
    if command -v uv &> /dev/null; then
        print_success "UV is already installed: $(uv --version)"
    else
        echo "Installing UV..."
        pip install --quiet uv
        print_success "UV installed successfully"
    fi
    
    uv --version
}

# Step 4: Virtual Environment Setup
setup_venv() {
    print_header "Step 4: Creating Virtual Environment"
    
    cd "$PROJECT_ROOT"
    
    if [ -d "$VENV_PATH" ]; then
        print_warning "Virtual environment already exists at $VENV_PATH"
        read -p "Do you want to recreate it? (y/N): " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            print_warning "Removing existing virtual environment..."
            rm -rf "$VENV_PATH"
        else
            print_success "Using existing virtual environment"
            return 0
        fi
    fi
    
    echo "Creating virtual environment with UV..."
    uv venv "$VENV_PATH"
    print_success "Virtual environment created at $VENV_PATH"
    
    # Verify venv creation
    if [ -f "$VENV_PATH/bin/python" ]; then
        print_success "Python interpreter: $VENV_PATH/bin/python"
    else
        print_error "Failed to create virtual environment"
        exit 1
    fi
}

# Step 5: CUDA Toolkit Compatibility Check
check_cuda_toolkit() {
    print_header "Step 5: Verifying CUDA Toolkit Compatibility"

    if ! command -v nvidia-smi &> /dev/null; then
        print_error "nvidia-smi not found. NVIDIA driver/GPU not detected."
        exit 1
    fi

    local gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
    local driver_version=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1)
    local gpu_compute_cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1)
    echo "Detected GPU: $gpu_name"
    echo "NVIDIA Driver: $driver_version"
    echo "GPU Compute Capability: $gpu_compute_cap"

    if ! command -v nvcc &> /dev/null; then
        print_warning "nvcc not found. Attempting automatic CUDA toolkit installation..."
        if ! attempt_cuda_upgrade; then
            print_error "CUDA auto-install failed and nvcc is still unavailable."
            exit 1
        fi
    fi

    local nvcc_version=$(nvcc --version | awk '/release/ {print $6}' | sed 's/,//')
    echo "CUDA Toolkit (nvcc): $nvcc_version"

    if version_ge "$nvcc_version" "$REQUIRED_CUDA_VERSION"; then
        print_success "CUDA toolkit $nvcc_version meets minimum requirement (>= $REQUIRED_CUDA_VERSION)"
    else
        print_warning "CUDA toolkit $nvcc_version is older than $REQUIRED_CUDA_VERSION"
        print_warning "Attempting automatic CUDA upgrade..."

        attempt_cuda_upgrade || true
        if command -v nvcc &> /dev/null; then
            nvcc_version=$(nvcc --version | awk '/release/ {print $6}' | sed 's/,//')
            echo "CUDA Toolkit after upgrade attempt: $nvcc_version"
        fi

        if version_ge "$nvcc_version" "$REQUIRED_CUDA_VERSION"; then
            print_success "CUDA upgraded to compatible version $nvcc_version (>= $REQUIRED_CUDA_VERSION)"
            return 0
        fi

        local compute_major=$(echo "$gpu_compute_cap" | cut -d'.' -f1)
        if [ "$compute_major" -ge 12 ] 2>/dev/null; then
            print_warning "Applying compatibility workaround for Blackwell + older nvcc"
            configure_cuda_arch_fallback "8.9+PTX"
            print_warning "Proceeding with fallback mode (reduced kernel optimization)"
        else
            print_error "CUDA toolkit remains too old and no safe fallback was selected."
            echo "Install CUDA ${REQUIRED_CUDA_VERSION}+ and re-run setup."
            exit 1
        fi
    fi
}

# Step 6: Install Dependencies
install_dependencies() {
    print_header "Step 6: Installing SGLang and Dependencies (including Jupyter)"
    
    cd "$PROJECT_ROOT"

    echo "Installing system dependency: numactl..."
    if command -v apt-get &> /dev/null; then
        if [ "$(id -u)" -eq 0 ]; then
            apt-get update
            apt-get install -y numactl
        else
            sudo apt-get update
            sudo apt-get install -y numactl
        fi
        print_success "numactl installed successfully"
    else
        print_warning "apt-get not found; skipping numactl installation"
    fi
    
    echo "Installing packages with UV..."
    echo "This may take several minutes..."
    
    # Install from requirements.txt
    uv pip install --python "$VENV_PATH/bin/python" -r requirements.txt --find-links https://flashinfer.ai
    
    print_success "All dependencies installed successfully"
    
    # Verify critical packages
    echo -e "\nVerifying installations:"
    "$VENV_PATH/bin/python" -c "import sglang; print('  ✓ sglang:', sglang.__version__)" 2>/dev/null || print_warning "sglang verification failed"
    "$VENV_PATH/bin/python" -c "import openai; print('  ✓ openai installed')" 2>/dev/null || print_warning "openai verification failed"
    "$VENV_PATH/bin/python" -c "import jupyter; print('  ✓ jupyter installed')" 2>/dev/null || print_warning "jupyter verification failed"
}

# Summary
print_summary() {
    print_header "Setup Complete! 🎉"
    
    echo -e "${GREEN}All setup steps completed successfully!${NC}\n"
    echo "Next steps:"
    echo "  1. Activate the virtual environment:"
    echo -e "     ${YELLOW}source .venv/bin/activate${NC}"
    echo "     or"
    echo -e "     ${YELLOW}source activate_venv.sh${NC}"
    echo ""
    echo "  2. Start Jupyter:"
    echo -e "     ${YELLOW}jupyter notebook${NC}"
    echo ""
    echo "  3. Open the notebook:"
    echo -e "     ${YELLOW}notebooks/phase1_qwen3_baseline_chatbot.ipynb${NC}"
    echo ""
    echo "  4. To deactivate the venv later:"
    echo -e "     ${YELLOW}deactivate${NC}"
    echo ""
    echo -e "For more information, see ${BLUE}SETUP.md${NC}"
}

################################################################################
# Main Execution
################################################################################

main() {
    echo -e "${BLUE}"
    echo "╔════════════════════════════════════════╗"
    echo "║   Qwen3-OmniRAG Setup Script          ║"
    echo "║   Complete Environment Configuration   ║"
    echo "╚════════════════════════════════════════╝"
    echo -e "${NC}"
    
    setup_git
    setup_python
    
    # Check hardware requirements
    echo ""
    print_header "Hardware Requirements Check"
    echo "Verifying GPU, Storage, and RAM meet project requirements..."
    echo ""
    
    local gpu_check=0
    local storage_check=0
    local ram_check=0
    
    check_gpu || gpu_check=$?
    check_storage || storage_check=$?
    check_ram || ram_check=$?
    
    # Evaluate results
    if [ $gpu_check -ne 0 ] || [ $storage_check -ne 0 ]; then
        echo ""
        print_error "Critical requirements not met!"
        echo ""
        echo "Project Requirements:"
        echo "  • GPU: ≥ ${REQUIRED_GPU_VRAM_GB}GB VRAM (for SFT with QLoRA)"
        echo "  • Storage: ≥ ${REQUIRED_STORAGE_GB}GB (for model, dataset, checkpoints)"
        echo "  • RAM: ≥ ${REQUIRED_RAM_GB}GB (recommended)"
        echo ""
        echo "Please upgrade your hardware or use a cloud instance with sufficient resources."
        echo "Recommended: L4 (22GB), A100 (40GB) or similar GPU with 200GB SSD storage"
        exit 1
    fi
    
    if [ $ram_check -ne 0 ]; then
        print_warning "RAM below recommended, but continuing setup..."
        echo "Consider using streaming datasets to reduce memory usage"
        echo ""
    fi
    
    echo ""
    print_success "All hardware requirements satisfied!"
    echo ""
    
    setup_uv
    setup_venv
    check_cuda_toolkit
    install_dependencies
    print_summary
}

# Run main function
main
