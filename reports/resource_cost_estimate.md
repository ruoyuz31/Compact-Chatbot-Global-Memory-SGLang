# Phase 1 — Resource & Cost Estimate

> **Date:** 2026-02-07
> **Scope:** Qwen3 OmniRAG phases (SFT, DPO, MoE analysis, RAG, multimodal, deployment)

## Assumptions
- Core training target: Qwen3-8B with QLoRA.
- Inference targets: Qwen3-8B and Qwen3-30B-A3B (MoE analysis).
- Cloud options: 1×A100 (40GB) or 2×L4.
- Dataset sizes are moderate (instruction tuning in the low millions of tokens).

## How the VRAM / RAM Estimates Are Derived
- **GPU VRAM** is estimated from model size + optimizer/adapter overhead + KV cache.
    - SFT with QLoRA on 8B model:
        - QLoRA: Model weights are reduced by 4-bit quantization, but LoRA adapters add a small number of parameters (e.g., rank × hidden size × 2 for attention + MLP).
          - Model weights: 4 bits/param → 8B × 0.5 bytes/param = ~4GB
          - LoRA adapters (FP 16): 5% of base model size 5% x 8B x 2 byte/param = ~0.8GB
          - Optimizer state for adapters (e.g., Adam):
            - Gradients (FP16): 2 bytes/param → ~0.8GB
            - 1st and 2nd Momentums (FP32): 2 x 4 bytes/param → ~3.2GB
            - master weights (FP32): 4 bytes/param → ~1.6GB
            - Total optimizer state for adapters: 14 bytes/param → ~5.6GB
        - overhead for activations, temporary tensors, and model parallelism can add additional VRAM needs, especially for larger models or longer contexts: 10%–30% buffer is recommended, which is around 5 GB. 
        - Total VRAM for SFT ≈ 4GB (model) + 0.8GB (adapters) + 5.6GB (optimizer) + 5GB (overhead) → ~15.4GB depending on optimizations and batch size.
    - Inference with KV cache:
        - Base model: parameters × bytes/param
          - for Qwen3-8B, FP16 ≈ 8B parameters × 2 bytes/param = ~16GB for base weights.
        - KV cache: grows with 2 (key + value) x batch size × sequence length × layers × hidden size.
          - Qwen3-8B with 8k context
          - layers: 36
          - hidden size: 4096
          - batch size: 2
          - KV cache ≈ 2 x 2 x 8192 x 36 x 4096 x 2 bytes ≈ 4.5GB
        - Overhead for activations, temporary tensors, and model parallelism can add additional VRAM needs, especially for larger models or longer contexts: 10%–30% buffer is recommended, which is around 5 GB. 
        - Total VRAM for inference ≈ 16GB (model) + 4.5GB (KV cache) + 5GB (overhead) → ~26GB depending on optimizations and batch size.
- **CPU RAM** is estimated from preprocessing + dataset caching + embedding/indexing needs.
	- Tokenization + dataset processing (assume 1B token dataset).
    	 - **Raw text cache / prompt strings**: depends on UTF‑8 length; assume ~4–8 bytes/token → **~4–8 GB**
        - **Token IDs**: int32 → 4 bytes/token → $1\text{B} \times 4\text{B} \approx 4\text{GB}$ → **~4 GB**
        - **Attention masks / lengths / offsets**: ~2–4 bytes/token → **~2–4 GB**
        - **Dataloader / shuffle buffers**: typically 1–2× a shard → **~4–8 GB**
        - **Python overhead / logging / misc**: **~4–8 GB**
        - **Total RAM target**: **~32 GB** (conservative, allows headroom).
        - **Allow streaming**: Token, attention and text become 1GB, buffer become 2GB, others are the same, total becomes ~20GB.
	




## Resource Estimates (Typical)

| Component | GPU VRAM | CPU/RAM | Storage | Notes |
|---|---:|---:|---:|---|
| SFT (QLoRA, 8B) | 24–40GB | 16–32GB RAM | 50–200GB | Batch size 1–2, seq 4k–8k |
| DPO (8B) | 24–40GB | 16–32GB RAM | 50–200GB | Similar to SFT, extra pairs |
| MoE 30B inference | 48–80GB | 16–32GB RAM | 50–200GB | May need 2 GPUs or lower batch |
| RAG indexing | 0–16GB | 32–64GB RAM | 50–500GB | CPU/RAM for embedding/index |
| Multimodal (VL-8B) | 24–40GB | 16–32GB RAM | 50–200GB | Vision preprocessing + inference |
| Serving (vLLM) | 24–80GB | 16–32GB RAM | 50–200GB | Depends on model + context |

## Cost Estimation (Order-of-Magnitude)

| Phase | GPU Hours | GPU Type | Estimate Notes |
|---|---:|---|---|
| SFT | 10–40 | 1×A100 or 2×L4 | Depends on epochs + dataset size |
| DPO | 10–30 | 1×A100 or 2×L4 | Preference pairs size |
| MoE analysis | 5–15 | 2×L4 or 1×A100 | Mostly inference |
| RAG + Eval | 5–20 | 1×L4 or CPU | Embeddings can run on GPU or CPU |
| Multimodal | 5–20 | 1×A100 or 2×L4 | Image QA workloads |
| Deployment tests | 5–15 | 1×L4 | vLLM profiling |

## FLOPs & Time Estimate (SFT with QLoRA, Qwen3‑8B)

**Assumptions (QLoRA)**
- Tokens processed: **1B** (typical SFT)
- Model size: **8B params**
- Forward compute per token: **~2 × params** (full model forward)
- Backward compute per token: **~0.5 × adapter params, negligible** (adapters only)
- Epochs: 2
- Iterations per token: 1

**Compute**
FLOPS = Tokens × Model size × (2.5 × params) × Epochs × Iterations per token = 1B × 8B × 2 × 2 × 1 = **32 × 10^18 FLOPs** (32 EFLOPs)

**Time (order‑of‑magnitude)**
- 1×A100 (312TFLOPS) (40GB): (assuming 40% MFU with FlashAttention and QLoRA and kernal fusion) ~ 32 EFLOPs / (0.4 × 312 TFLOPS) ≈ **~100 hours**

## Dataset estimation

**Assumptions**
- GPU hours for SFT: 10 hours (budget constraint)
- Throughput: 2,500–3,000 tokens/s (optimized with FlashAttention-2 and Unsloth or vLLM training)
- Tokens per sample: 1,000 (prompt + RAG context + answer)

In 2026, the **Qwen3-8B** is so heavily overtrained (36T tokens) that its SFT scaling law is extremely aggressive. This is great news for your 10-hour A100 budget.

To find your "right" dataset size, we need to calculate your **Token Throughput** and then apply the **Rectified Scaling Law** to see where your 10 hours will take you on the curve.

---

### 1. Throughput Calculation (10 GPU Hours)

On an A100 using QLoRA with a sequence length of **2048**, you can expect a throughput of roughly **2,500 to 3,000 tokens per second** (optimized with `FlashAttention-2` and `Unsloth` or `vLLM` training).

* **Total Seconds:$10 \text{ hours} \times 3600 = 36,000 \text{ seconds}$** 
* **Total Token Budget ():$36,000 \times 2,750 \approx 99,000,000 \text{ tokens}$** 

**Your hard limit is ~100 Million tokens.**

#### Translation to Dataset Rows

If your average SFT row (Prompt + RAG Context + Answer) is **1,000 tokens**, you can train on **100,000 samples for 1 epoch**, or **33,000 samples for 3 epochs**.

---

### 2. Fitting the Rectified Scaling Law

Since Qwen3-8B starts with an enormous  (36 Trillion tokens), the "B" (learnable content) for general tasks is tiny. You will hit the "E" (error floor) very fast.

$$L(D) = \frac{B}{36T + D^\beta} + E$$

Because  ($36T \gg D$ ($100M$),), the denominator is dominated by the pretraining data. This means your SFT "scaling" is actually a **linear alignment phase**.

#### Recommended Dataset Strategy

| Data Quality | Samples | Result | Recommendation |
| --- | --- | --- | --- |
| **High (Manual/Verified)** | 5k – 10k | Sharp drop in Loss | **Gold Standard.** Best for your 10h budget. |
| **Medium (Synthetic)** | 50k – 100k | Gradual plateau | Good, but risk of "brain rot" (mode collapse). |
| **Low (Web Scraping)** | 500k+ | Loss may increase | **Avoid.** You will exceed your 10h budget. |

---

### 3. Data Scaling Recommendation for OmniRAG

For a RAG-focused project, the scaling law for **"Faithfulness"** (only answering using provided context) is steeper than general chat. You don't need 100M tokens.

**The "Smart 10-Hour" Plan:**

1. **Target Size:** **20,000 high-quality samples.**
2. **Composition:** * 50% RAG-Reasoning (Chain of Thought).
* 30% "I don't know" samples (to prevent hallucinations).
* 20% Tool-use/API calling.


3. **Optimization:** Use **3 Epochs**. Scaling laws for SFT show that for small, high-quality datasets, 3 epochs often reach a lower  than 1 epoch on a 3x larger, noisier dataset.

---

### 4. How to do the Curve Fitting

Before you commit the full 10 hours, do a **"1-Hour Pilot"**:

1. Train on 10% of your data for 1 hour.
2. Record the loss at 10-minute intervals.
3. Use a simple Python script to fit a power law (($y = ax^{-b} + c$).).
4. If the curve is already flat (horizontal) at hour 1, **STOP**. You have already hit the "Rectified Floor" for that model's capacity.


## Storage Planning
To build your **Qwen3-8B OmniRAG** project with a 10-hour A100 budget, you need to plan for **storage elasticities**. Because you are using **QLoRA**, your storage needs are significantly lower than full fine-tuning, but the "hidden" overhead of checkpoints can still fill a disk quickly.

Here is the storage breakdown for your Phase 1 estimate:

### 1. Storage Breakdown Table

| Component | Estimated Size | Details |
| --- | --- | --- |
| **Original Model** | **~16 GB** | Qwen3-8B in FP16/BF16 (Standard format). |
| **Training Dataset** | **~1 - 2 GB** | 100M tokens in JSONL (~500MB compressed Parquet). |
| **SFT Results (Adapters)** | **~200 - 500 MB** | Final trained LoRA weights (only 1-3% of model size). |
| **Checkpoints** | **~10 - 50 GB** | **This is the main variable.** (See below). |
| **Python Environment** | **~5 - 10 GB** | PyTorch, Transformers, CUDA toolkits, and dependencies. |
| **Total Recommended** | **~100 GB** | Safe minimum for a single experimentation run. |

---

### 2. Managing the "Checkpoint Tax"

During your 10-hour run, your training script (like Hugging Face `Trainer`) will save the state of the model periodically so you can resume if the A100 crashes.

* **LoRA-only Checkpoints:** If you only save the "adapter" weights and the optimizer state for those weights, each checkpoint is small (~500 MB).
* **Full-State Checkpoints:** If your script is misconfigured to save the "fused" model or full optimizer states, each checkpoint could be **~30 GB**.
* **Strategy:** Set `save_total_limit=3` in your training arguments. This ensures that as a new checkpoint is created, the oldest one is deleted, capping your checkpoint storage at **~1.5 GB** (for LoRA) or **~90 GB** (for full-state).

---

### 3. Dataset Storage Formats

Since you are targeting 100M tokens, the format you choose changes your disk footprint and your **CPU RAM** (which we discussed earlier):

1. **JSONL (Raw):** ~1.5 GB. Easy to read/edit, but slow for the dataloader.
2. **Parquet (Compressed):** ~600 MB. Very fast for "Streaming" datasets.
3. **Tokenized (Pre-processed):** ~800 MB. This is the "Ready-to-Train" version. Storing this saves you about 15–20 minutes of CPU time at the start of your 10-hour window.

---

### 4. The "Merged" Model (Post-SFT)

Once you finish SFT, you will likely want to "merge" your LoRA adapters back into the original Qwen3 weights for faster RAG inference.

* **Original:** 16 GB
* **Merged Result:** **16 GB**
* **Total needed for both:** **32 GB** (You need both on disk during the merging process).

---

#### Phase 1 Storage Recommendation

For your VM or Cloud Instance, I recommend a **200 GB Balanced SSD**.

* **100 GB** for the active project.
* **100 GB** "buffer" for unexpected logging, Docker images, and multiple versions of your SFT results as you iterate on your scaling law curve fitting.



## Cost Estimation

**Assumptions:**
- GPU: A100 (40GB) at $2.50/hour (on-demand).
- Storage: $0.10/GB/month for SSD.
- Data transfer: Negligible for this scale.
- Total GPU hours: 10 hours for SFT, plus 5 hours for DPO and 5 hours for RAG evaluation.
- Total storage: 100 GB for the project for 1 month.
- Total price = (GPU hours × GPU cost) + (Storage GB × Storage cost) = (20 hours × $2.50) + (100 GB × $0.10) = $50 + $10 = **$60**.
