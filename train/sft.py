"""Supervised fine-tuning (SFT) with QLoRA for Qwen3.

Example:
  python train/sft.py \
    --model_name Qwen/Qwen3-8B \
    --dataset_name tatsu-lab/alpaca \
    --output_dir outputs/sft-qwen3-8b \
    --lora_r 16 --lora_alpha 32 --lora_dropout 0.05 \
    --max_seq_length 4096 --num_train_epochs 1
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
)


@dataclass
class SFTArgs:
    model_name: str = field(default="Qwen/Qwen3-8B")
    dataset_name: str = field(default="tatsu-lab/alpaca")
    dataset_split: str = field(default="train")
    output_dir: str = field(default="outputs/sft-qwen3-8b")
    max_seq_length: int = field(default=4096)
    per_device_train_batch_size: int = field(default=1)
    gradient_accumulation_steps: int = field(default=8)
    learning_rate: float = field(default=2e-4)
    num_train_epochs: float = field(default=1.0)
    warmup_ratio: float = field(default=0.03)
    weight_decay: float = field(default=0.0)
    logging_steps: int = field(default=10)
    save_steps: int = field(default=200)
    save_total_limit: int = field(default=2)
    seed: int = field(default=42)

    # LoRA
    lora_r: int = field(default=16)
    lora_alpha: int = field(default=32)
    lora_dropout: float = field(default=0.05)
    target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]
    )


def format_example(example: dict) -> str:
    instruction = example.get("instruction", "").strip()
    inp = example.get("input", "").strip()
    output = example.get("output", "").strip()
    if inp:
        prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{inp}\n\n### Response:\n{output}"
    else:
        prompt = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"
    return prompt


def main() -> None:
    parser = HfArgumentParser(SFTArgs)
    (args,) = parser.parse_args_into_dataclasses()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for QLoRA SFT.")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        device_map="auto",
        quantization_config=bnb_config,
    )

    model = prepare_model_for_kbit_training(model)
    target_modules = args.target_modules
    if isinstance(target_modules, str):
        target_modules = [m.strip() for m in target_modules.split(",") if m.strip()]
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    dataset = load_dataset(args.dataset_name, split=args.dataset_split)

    def tokenize_fn(batch: dict) -> dict:
        text = [format_example(ex) for ex in batch]
        tokenized = tokenizer(
            text,
            truncation=True,
            max_length=args.max_seq_length,
            padding=False,
        )
        return tokenized

    tokenized_ds = dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing dataset",
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=True,
        optim="paged_adamw_8bit",
        report_to="none",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds,
        data_collator=data_collator,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
