# Phase 0 Baseline Report

**Date:** 2026-02-06
**Hardware:** Colab A100
**Model:** Qwen3 (set via `QWEN3_MODEL`, default `Qwen/Qwen3-8B`)

## Environment
- CUDA available: True
- GPU: NVIDIA A100-SXM4-40GB
- CUDA version: 12.6
- PyTorch version: 2.9.0+cu126

## Prompt Suite
- 5 prompts (reasoning, summarization, coding, math, evaluation plan)

## Results (per prompt)
| Prompt | Gen Tokens | Latency (s) | Tokens/s | Temperature | Top-p | Top-k |
|---|---:|---:|---:|---:|---:|---:|
| Explain the difference between precision and recall in one paragraph. | 256 | 14.70 | 17.41 | 0.7 | 0.9 | 50 |
| Summarize the benefits of retrieval-augmented generation in 3 bullet points. | 256 | 13.63 | 18.79 | 0.7 | 0.9 | 50 |
| Write a short Python function to compute Fibonacci numbers iteratively. | 256 | 13.61 | 18.81 | 0.7 | 0.9 | 50 |
| Solve: If a train travels 120 km in 2 hours, what is its average speed? | 256 | 13.59 | 18.84 | 0.7 | 0.9 | 50 |
| Provide a concise plan to evaluate an LLM for reasoning tasks. | 256 | 13.60 | 18.82 | 0.7 | 0.9 | 50 |

## Notes
- Hugging Face auth warning appeared (HF_TOKEN not set in Colab); model download still succeeded.
