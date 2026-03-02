#!/usr/bin/env bash
set -euo pipefail

CONFIG=${1:-train/sft_config.yaml}

python -m train.sft \
  --model_name "$(python - <<'PY'
import yaml
cfg=yaml.safe_load(open("$CONFIG"))
print(cfg["model_name"])
PY)" \
  --dataset_name "$(python - <<'PY'
import yaml
cfg=yaml.safe_load(open("$CONFIG"))
print(cfg["dataset_name"])
PY)" \
  --dataset_split "$(python - <<'PY'
import yaml
cfg=yaml.safe_load(open("$CONFIG"))
print(cfg["dataset_split"])
PY)" \
  --output_dir "$(python - <<'PY'
import yaml
cfg=yaml.safe_load(open("$CONFIG"))
print(cfg["output_dir"])
PY)" \
  --max_seq_length "$(python - <<'PY'
import yaml
cfg=yaml.safe_load(open("$CONFIG"))
print(cfg["max_seq_length"])
PY)" \
  --per_device_train_batch_size "$(python - <<'PY'
import yaml
cfg=yaml.safe_load(open("$CONFIG"))
print(cfg["per_device_train_batch_size"])
PY)" \
  --gradient_accumulation_steps "$(python - <<'PY'
import yaml
cfg=yaml.safe_load(open("$CONFIG"))
print(cfg["gradient_accumulation_steps"])
PY)" \
  --learning_rate "$(python - <<'PY'
import yaml
cfg=yaml.safe_load(open("$CONFIG"))
print(cfg["learning_rate"])
PY)" \
  --num_train_epochs "$(python - <<'PY'
import yaml
cfg=yaml.safe_load(open("$CONFIG"))
print(cfg["num_train_epochs"])
PY)" \
  --warmup_ratio "$(python - <<'PY'
import yaml
cfg=yaml.safe_load(open("$CONFIG"))
print(cfg["warmup_ratio"])
PY)" \
  --weight_decay "$(python - <<'PY'
import yaml
cfg=yaml.safe_load(open("$CONFIG"))
print(cfg["weight_decay"])
PY)" \
  --logging_steps "$(python - <<'PY'
import yaml
cfg=yaml.safe_load(open("$CONFIG"))
print(cfg["logging_steps"])
PY)" \
  --save_steps "$(python - <<'PY'
import yaml
cfg=yaml.safe_load(open("$CONFIG"))
print(cfg["save_steps"])
PY)" \
  --save_total_limit "$(python - <<'PY'
import yaml
cfg=yaml.safe_load(open("$CONFIG"))
print(cfg["save_total_limit"])
PY)" \
  --seed "$(python - <<'PY'
import yaml
cfg=yaml.safe_load(open("$CONFIG"))
print(cfg["seed"])
PY)" \
  --lora_r "$(python - <<'PY'
import yaml
cfg=yaml.safe_load(open("$CONFIG"))
print(cfg["lora_r"])
PY)" \
  --lora_alpha "$(python - <<'PY'
import yaml
cfg=yaml.safe_load(open("$CONFIG"))
print(cfg["lora_alpha"])
PY)" \
  --lora_dropout "$(python - <<'PY'
import yaml
cfg=yaml.safe_load(open("$CONFIG"))
print(cfg["lora_dropout"])
PY)" \
  --target_modules "$(python - <<'PY'
import yaml
cfg=yaml.safe_load(open("$CONFIG"))
print(','.join(cfg["target_modules"]))
PY)"
