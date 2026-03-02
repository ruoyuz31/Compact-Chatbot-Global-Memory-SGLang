# Virtual Environment Setup Guide

## Quick Start

### 1. Create and Setup Virtual Environment
```bash
./setup_venv.sh
```

This will:
- Install `uv` if not present
- Create a virtual environment in `.venv/`
- Install sglang and all dependencies optimized for A100/H100

### 2. Activate Virtual Environment

**For Bash/Zsh:**
```bash
source .venv/bin/activate
```

Or use the helper script:
```bash
source activate_venv.sh
```

**For Fish:**
```bash
source .venv/bin/activate.fish
```

### 3. Using in Jupyter Notebook

The notebook is already configured to use the virtual environment automatically. Just run cell 4 and it will detect and use `.venv/`.

### 4. Deactivate
```bash
deactivate
```

## Manual Installation

If you prefer to install packages manually:
```bash
source .venv/bin/activate
uv pip install -r requirements.txt --find-links https://flashinfer.ai
```

## Verifying Installation
```bash
source .venv/bin/activate
python -c "import sglang; print('sglang version:', sglang.__version__)"
```

## Benefits of Using Virtual Environment

✅ Isolated dependencies per project
✅ No root user warnings
✅ Easy to recreate and share
✅ Clean system Python installation
✅ Better dependency management
