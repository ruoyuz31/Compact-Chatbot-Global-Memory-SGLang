"""Download and save the base Qwen3 model locally (no optimization)."""

from __future__ import annotations

import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="Qwen/Qwen3-8B")
    parser.add_argument("--output_dir", default="/content/qwen3-8b-base")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_name)

    tokenizer.save_pretrained(args.output_dir)
    model.save_pretrained(args.output_dir)

    print(f"Saved base model to: {args.output_dir}")


if __name__ == "__main__":
    main()
