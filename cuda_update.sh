#!/bin/bash

# 1. Define Versions (Adjusting for Blackwell Support)
CUDA_VERSION="13.1"
DISTRO="ubuntu2404" # Change to ubuntu2204 if on an older LTS
ARCH="x86_64"

echo "--- Starting CUDA ${CUDA_VERSION} Installation for Blackwell ---"

# 2. Remove old CUDA GPG keys and repo (to avoid conflicts)
sudo apt-get purge -y "*cublas*" "*cufft*" "*curand*" "*cusolver*" "*cusparse*" "*npp*" "*nvjpeg*" "cuda*" "nsight*" 
sudo apt-get autoremove -y

# 3. Setup the Repository
wget https://developer.download.nvidia.com/compute/cuda/repos/${DISTRO}/${ARCH}/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update

# 4. Install CUDA Toolkit and Driver (R580+ is required for Blackwell)
echo "Installing CUDA Toolkit and compatible drivers..."
sudo apt-get -y install cuda-toolkit-13-1 nvidia-driver-580-open

# 5. Set Environment Variables
echo "Configuring environment variables..."
export PATH=/usr/local/cuda-${CUDA_VERSION}/bin${PATH:+:${PATH}}
export LD_LIBRARY_PATH=/usr/local/cuda-${CUDA_VERSION}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}

# Make changes permanent in .bashrc
if ! grep -q "cuda-${CUDA_VERSION}" ~/.bashrc; then
    echo "export PATH=/usr/local/cuda-${CUDA_VERSION}/bin:\$PATH" >> ~/.bashrc
    echo "export LD_LIBRARY_PATH=/usr/local/cuda-${CUDA_VERSION}/lib64:\$LD_LIBRARY_PATH" >> ~/.bashrc
fi

echo "--- Installation Complete ---"
echo "Please REBOOT your machine now."
echo "After reboot, verify with: nvcc --version and nvidia-smi"