#!/usr/bin/env bash
set -euo pipefail

echo "== System =="
uname -a

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "== GPU =="
  nvidia-smi
else
  echo "nvidia-smi not found"
  exit 1
fi

echo "== Python =="
python -V

python - <<'PY'
import torch
import transformers
import datasets
import peft
import bitsandbytes as bnb

print("torch:", torch.__version__, "cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
print("transformers:", transformers.__version__)
print("datasets:", datasets.__version__)
print("peft:", peft.__version__)
print("bitsandbytes:", bnb.__version__)
PY

echo "== SFT script check =="
python -m train.sft --help >/dev/null

echo "All checks passed."
