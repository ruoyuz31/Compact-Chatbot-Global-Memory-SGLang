# Setup Scripts Overview

## Primary Setup Script

### 🔧 `setup.sh` - **USE THIS ONE**

The main, comprehensive setup script that handles everything:
- Git configuration (username & email)
- Python environment verification
- Jupyter notebook support
- UV package manager installation
- Virtual environment creation
- SGLang and dependencies installation

**Usage:**
```bash
./setup.sh
```

**Documentation:** See [SETUP.md](SETUP.md) for detailed instructions.

---

## Helper Scripts

### 📂 `activate_venv.sh`

Quick helper to activate the virtual environment.

**Usage:**
```bash
source activate_venv.sh
```

**Alternative:**
```bash
source .venv/bin/activate
```

---

## Legacy Scripts (Superseded by setup.sh)

These scripts are kept for reference but are now integrated into `setup.sh`:

### ⚙️ `configure_git.sh`
- **Function:** Configure git username and email
- **Now in:** `setup.sh` Step 1
- **Still works independently:** Yes

### 🐍 `setup_venv.sh`
- **Function:** Create virtual environment and install packages
- **Now in:** `setup.sh` Steps 4-6  
- **Still works independently:** Yes (but setup.sh is more complete)

---

## Training Scripts

These are separate and domain-specific:

### 🚂 `train/run_sft.sh`
Training script for supervised fine-tuning (separate workflow)

### 🧪 `train/test_sft_env.sh`
Test script for SFT environment verification

---

## Quick Reference

| Task | Command |
|------|---------|
| **First-time setup** | `./setup.sh` |
| **Activate venv** | `source activate_venv.sh` |
| **Configure git only** | `./configure_git.sh` |
| **Recreate venv only** | `./setup_venv.sh` |
| **Manual setup** | Follow [SETUP.md](SETUP.md) |

---

## Recommended Workflow

1. **Initial setup:** Run `./setup.sh` once
2. **Daily work:** 
   ```bash
   source activate_venv.sh
   jupyter notebook
   ```
3. **Update packages:** 
   ```bash
   source .venv/bin/activate
   uv pip install <package>
   ```

For any issues, consult [SETUP.md](SETUP.md) troubleshooting section.
