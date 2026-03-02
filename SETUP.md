# Qwen3-OmniRAG Setup Guide

Complete setup instructions for the Qwen3-OmniRAG project environment.

---

## 🚀 Quick Start (Automated Setup)

Run the automated setup script to configure everything:

```bash
./setup.sh
```

This single command will:
- ✅ Configure Git username and email
- ✅ Verify Python version (3.10+ required)
- ✅ Check GPU requirements (≥22GB VRAM for L4/A100)
- ✅ Check storage requirements (≥100GB available)
- ✅ Check RAM requirements (≥16GB recommended)
- ✅ Install UV package manager
- ✅ Create virtual environment
- ✅ Install SGLang and all dependencies (including Jupyter)

**Setup time:** ~5-10 minutes (depending on internet speed)

---

## 📋 Manual Setup (Step-by-Step)

If you prefer to set up manually or need to troubleshoot, follow these steps:

### Step 1: Git Configuration

Configure your Git identity:

```bash
git config --global user.name "ruoyuz31"
git config --global user.email "ruoyuz95@gmail.com"
```

Verify:
```bash
git config --global user.name
git config --global user.email
```

### Step 2: Python Environment Verification

Check Python version (3.10 or higher required):

```bash
python3 --version
```

**Required:** Python 3.10+  
**Current system:** Python 3.11.10 ✓

If you need to install/upgrade Python:
```bash
# Ubuntu/Debian
sudo apt update
sudo apt install python3.11 python3.11-venv

# macOS
brew install python@3.11
```

### Step 3: CUDA Toolkit Verification

Check CUDA version (≥12.8 required):

```bash
nvcc --version
```

**Required:** CUDA ≥ 12.8  
**Supported:** 12.8, 12.9, 13.0, and later

If you need to install/upgrade CUDA:
```bash
# Ubuntu/Debian
sudo apt update
sudo apt install -y cuda-toolkit-12-8
# Or for newer versions:
# sudo apt install -y cuda-toolkit-12-9
# sudo apt install -y cuda-toolkit-13-0

# Then add CUDA to PATH (add to ~/.bashrc or ~/.zshrc):
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

The automated setup script will verify and upgrade CUDA if needed.

### Step 4: Hardware Requirements Check

Verify your system meets the project requirements:

```bash
# Check GPU
nvidia-smi

# Check available storage
df -h .

# Check RAM
free -h
```

**Minimum Requirements:**
- **GPU:** ≥22GB VRAM (L4, A100, or similar)
- **Storage:** ≥100GB available (200GB recommended)
- **RAM:** ≥16GB (32GB recommended)

The automated setup script will verify these requirements automatically.

### Step 5: Install UV Package Manager

UV is a fast Python package installer and resolver:

```bash
pip install uv
```

Verify installation:
```bash
uv --version
```

### Step 6: Create Virtual Environment

Create an isolated Python environment:

```bash
cd /root/Qwen3-OmniRAG  # or wherever your project is located
uv venv .venv
```

Activate the environment:

**Linux/macOS (Bash/Zsh):**
```bash
source .venv/bin/activate
```

**Or use the helper script:**
```bash
source activate_venv.sh
```

**Fish shell:**
```bash
source .venv/bin/activate.fish
```

### Step 7: Install SGLang and Dependencies

Install all required packages in the virtual environment:

```bash
source .venv/bin/activate
uv pip install -r requirements.txt --find-links https://flashinfer.ai
```

This installs:
- **sglang[all]** - Main framework (with GPU support)
- **jupyter** - Notebook interface
- **ipykernel** - Jupyter kernel support
- **openai** - API compatibility
- **requests** - HTTP utilities
- **PyTorch** with CUDA support
- **FlashInfer** - Optimized attention kernels

---

## 🔍 Verification

After setup, verify everything is working:

### 1. Check Virtual Environment

```bash
source .venv/bin/activate
which python
# Should output: /root/Qwen3-OmniRAG/.venv/bin/python (or your project path)
```

### 2. Verify Package Installations

```bash
python -c "import sglang; print('sglang version:', sglang.__version__)"
python -c "import openai; print('openai:', openai.__version__)"
python -c "import jupyter; print('jupyter installed ✓')"
```

### 3. Test GPU Access (if available)

```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
nvidia-smi  # Check GPU status
```

---

## 📓 Using Jupyter Notebooks

### Start Jupyter

With virtual environment activated:

```bash
source .venv/bin/activate
jupyter notebook
```

Or specify the notebook directly:

```bash
jupyter notebook notebooks/phase1_qwen3_baseline_chatbot.ipynb
```

### Kernel Selection

The notebook should automatically use the virtual environment's Python interpreter. If not:

1. In Jupyter, go to **Kernel** → **Change Kernel**
2. Select **Python 3** (from `.venv`)

Or create a kernel explicitly:

```bash
source .venv/bin/activate
python -m ipykernel install --user --name=qwen3-omnirag --display-name "Qwen3-OmniRAG"
```

---

## 🛠️ Project Structure

```
Qwen3-OmniRAG/
├── setup.sh                 # 🔧 Main setup script
├── activate_venv.sh         # Quick venv activation
├── requirements.txt         # Python dependencies
├── SETUP.md                 # This file
├── .venv/                   # Virtual environment (created by setup)
├── notebooks/
│   └── phase1_qwen3_baseline_chatbot.ipynb
├── train/
│   ├── run_sft.sh
│   ├── sft.py
│   └── sft_config.yaml
└── docs/
    ├── project_plan.md
    └── learning_notes.ipynb
```

---

## 🔄 Daily Workflow

### Starting a Work Session

```bash
# 1. Navigate to project
cd /root/Qwen3-OmniRAG  # or your project path

# 2. Activate virtual environment
source .venv/bin/activate

# 3. Start Jupyter or run scripts
jupyter notebook
```

### Ending a Work Session

```bash
# Deactivate virtual environment
deactivate
```

---

## 📦 Package Management

### Installing New Packages

Always use UV with the virtual environment:

```bash
source .venv/bin/activate
uv pip install <package-name>
```

### Updating Requirements

After installing new packages, update requirements.txt:

```bash
uv pip freeze > requirements.txt
```

### Reinstalling All Packages

If you need to recreate the environment:

```bash
rm -rf .venv
./setup.sh
```

---

## 🐛 Troubleshooting

### Issue: "Command not found: uv"

**Solution:** Install UV first:
```bash
pip install uv
```

### Issue: "Python version too old"

**Solution:** Install Python 3.10 or higher:
```bash
# Check current version
python3 --version

# Install newer version (Ubuntu/Debian)
sudo apt install python3.11
```

### Issue: "Permission denied" when running setup.sh

**Solution:** Make the script executable:
```bash
chmod +x setup.sh
./setup.sh
```

### Issue: Virtual environment not activating in Jupyter

**Solution:** Restart Jupyter kernel or create a custom kernel:
```bash
source .venv/bin/activate
python -m ipykernel install --user --name=qwen3-omnirag
# Then select this kernel in Jupyter
```

### Issue: CUDA/GPU not detected

**Solution:** Verify NVIDIA drivers and CUDA:
```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"
```

### Issue: "No space left on device"

**Solution:** Check disk space and clean up:
```bash
df -h
# Clean pip cache
uv cache clean
```

---

## 🎯 Next Steps

After successful setup:

1. **Read the Project Plan:** `docs/project_plan.md`
2. **Start with Phase 1:** Open `notebooks/phase1_qwen3_baseline_chatbot.ipynb`
3. **Run the baseline:** Execute cells 1-4 to start the chatbot
4. **Explore features:** Test CoT reasoning and conversation memory

---

## 📚 Additional Resources

- **SGLang Documentation:** https://sgl-project.github.io/
- **UV Documentation:** https://github.com/astral-sh/uv
- **Qwen3 Model:** https://huggingface.co/Qwen/Qwen3-8B
- **FlashInfer:** https://flashinfer.ai/

---

## 💡 Tips

- **Use UV instead of pip:** It's faster and handles dependencies better
- **Keep venv activated:** While working on the project
- **Commit often:** Use git to track your progress
- **Check GPU usage:** Use `nvidia-smi` to monitor GPU utilization
- **Read the logs:** Server logs in the notebook show important debugging info

---

## ✅ Setup Checklist

- [ ] Git configured (username & email)
- [ ] Python 3.10+ installed and verified
- [ ] Hardware requirements met (GPU ≥22GB, Storage ≥100GB, RAM ≥16GB)
- [ ] UV package manager installed
- [ ] Virtual environment created (`.venv/`)
- [ ] All dependencies installed (including Jupyter)
- [ ] GPU/CUDA detected and working
- [ ] Can run Phase 1 notebook successfully

---

**Need help?** Check the troubleshooting section or review the notebook comments.

**Happy coding! 🚀**
