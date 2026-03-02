# Qwen3 OmniRAG — Detailed Phase Plan

This document expands the high-level project plan into actionable steps per phase, with clear inputs, outputs, and checkpoints.

---

## Phase 0 — Environment & Baseline (Colab A100)

**Goal:** Verify models run, establish baselines, avoid cloud cost.

### Steps
1. **Set up Colab runtime** — ✅ <mark>Completed 2026-02-06</mark>
   - Configure GPU runtime (A100) and install core dependencies: `torch`, `transformers`, `accelerate`, `bitsandbytes`.
   - Verify CUDA availability and record versions.
2. **Load baseline model** — ✅ <mark>Completed 2026-02-06</mark>
   - Load `Qwen3-4B` or `Qwen3-8B` with 4-bit quantization.
   - Validate a minimal prompt run to ensure inference works end-to-end.
3. **Create a prompt suite** — ✅ <mark>Completed 2026-02-06</mark>
   - Curate 10–20 short prompts covering reasoning, chat, and summarization.
   - Store prompts in a simple JSON or CSV for repeatability.
4. **Collect baseline metrics** — ✅ <mark>Completed 2026-02-06</mark>
   - Measure tokens/sec, VRAM usage, and latency across several prompt lengths.
   - Record outputs and any failures.
5. **Document results** — ✅ <mark>Completed 2026-02-06</mark>
   - Summarize baseline performance in a table.
   - Note any environment issues or mitigations.

### Outputs
- Notebook: `notebooks/phase0_baseline.ipynb`
- Report: `reports/baseline.md`

---

## Phase 1 — System Design & Capacity Planning

**Goal:** Define architecture, estimate resources, and project costs.

### Steps
1. **System design sketch** — ✅ <mark>Completed 2026-02-08</mark>
   - Define major components (training, RAG, multimodal, serving, eval).
   - Identify data flows and storage boundaries.
2. **RAM-based sizing** — ✅ <mark>Completed 2026-02-08</mark>
   - Confirm CPU RAM needed for tokenization + dataloader + caching.
   - Set RAM targets for in‑memory vs streaming datasets.
3. **FLOPs‑based dataset sizing** — ✅ <mark>Completed 2026-02-08</mark>
   - Estimate max token budget given GPU type and effective TFLOPs.
   - Bound SFT dataset size and epochs to fit time budget.
4. **Cost estimation** — ✅ <mark>Completed 2026-02-08</mark>
   - Translate FLOPs budget into GPU hours.
   - Estimate storage costs (persistent disks, object storage).
5. **Risk and fallback plan** — ✅ <mark>Completed 2026-02-08</mark>
   - Define minimum viable hardware options (e.g., A100 vs L4).
   - Identify scaling knobs (batch size, sequence length, LoRA rank).

### Outputs
- System design diagram: `docs/system_design.drawio`
- Resource and cost estimate: `docs/resource_cost_estimate.md`

---

## Phase 2 — Colab A100 Environment Setup (Initial SFT)

**Goal:** Use Colab A100 for initial training and save checkpoints to Google Drive (Colab A100 only for all phases).

### Steps
1. **Enable Colab A100**
   - Set runtime to A100 and verify CUDA with `torch.cuda.is_available()`.
2. **Install dependencies**
   - Install core packages (`torch`, `transformers`, `accelerate`, `bitsandbytes`).
3. **Mount Google Drive**
   - Mount Drive and set `output_dir` to a Drive path.
4. **Validate SFT toolchain**
   - Run `train/sft.py --help` in Colab to confirm the entrypoint.
5. **Save base model locally**
   - Download and save the initial `Qwen3-8B` weights (no optimization) to local storage.
6. **Load local model + run inference**
   - Load the locally saved model and run a short prompt to validate local inference.
7. **Run SFT with Mixture-of-Thoughts**
   - Use the locally saved base model and the `open-r1/Mixture-of-Thoughts` dataset for SFT.
8. **Scaling-law mini test (Colab)**
   - Train on ~100 samples and record loss vs samples.
   - Save the loss curve data for later scaling-law estimation.

### Outputs
- Verified Colab A100 environment
- Drive-backed checkpoint path

---

## Phase 3 — Supervised Fine-Tuning (SFT) with PEFT (Colab A100)

**Goal:** Teach instruction-following behavior efficiently on Colab A100.

### Steps
1. **Prepare SFT dataset** — ✅ <mark>Completed 2026-02-08</mark>
   - Use `open-r1/Mixture-of-Thoughts` and normalize format to `instruction`, `input`, `output` (or chat messages).
2. **Define PEFT configuration** — ✅ <mark>Completed 2026-02-08</mark>
   - Use QLoRA with LoRA ranks {8, 16, 32}.
   - Target attention and MLP projection modules.
3. **Rectified Scaling law estimation** — ✅ <mark>Completed 2026-02-08</mark>
   - run 1000 samples and extrapolate to 10k/20k/30k to find optimal sample size for 10-hour budget.
4. **Run SFT experiments** — ✅ <mark>Completed 2026-02-08</mark>
   - Execute training with gradient accumulation on Colab A100.
   - Track loss curves and checkpoints.
5. **Evaluate improvements**
   - Run the same prompt suite as Phase 0.
   - Compare outputs qualitatively and with simple metrics (e.g., BLEU or judge scores).
6. **Record ablation results**
   - Summarize rank ablation and context length effects.

### Outputs
- Script: `train/sft.py`
- LoRA adapters (saved checkpoints)
- Loss curves + ablation table
- Scaling-law mini curve (Phase 2)

---

## Phase 4 — Preference Alignment with DPO

**Goal:** Align outputs with human preferences without PPO.

### Steps
1. **Collect preference data**
   - Use or build chosen/rejected pairs.
   - Validate data quality and remove duplicates.
2. **Configure DPO training**
   - Freeze the reference model.
   - Set DPO hyperparameters (beta, batch size, max length).
3. **Run DPO**
   - Train on preference pairs.
   - Log training stability and loss trends.
4. **Evaluate alignment**
   - Compare against SFT-only model using LLM-as-judge.
   - Spot-check for instruction adherence and harmlessness.
5. **Summarize improvements**
   - Create before/after examples and win-rate stats.

### Outputs
- Script: `train/dpo.py`
- Alignment comparison table
- Qualitative examples

---

## Phase 5 — MoE Inference & Routing Analysis

**Goal:** Demonstrate MoE architecture understanding.

### Steps
1. **Load `Qwen3-30B-A3B`**
   - Use inference-optimized settings.
2. **Instrument routing data**
   - Capture expert activation statistics by layer.
3. **Run prompt probes**
   - Use prompt categories: math, chat, code, reasoning.
4. **Analyze utilization**
   - Compute routing entropy and per-expert load.
5. **Visualize results**
   - Generate plots and summarize findings.

### Outputs
- Script: `analysis/moe_routing.py`
- Expert utilization plots
- MoE analysis section in README

---

## Phase 6 — Retrieval-Augmented Generation (RAG)

**Goal:** Ground answers in external knowledge.

### Steps
1. **Ingest documents**
   - Support PDF/Markdown/HTML ingestion.
   - Normalize and store clean text.
2. **Chunk and embed**
   - Chunk using fixed size + overlap.
   - Create vector embeddings with a chosen model.
3. **Index and retrieve**
   - Build a vector index and (optionally) BM25 hybrid.
   - Implement top-k retrieval.
4. **Rerank retrieved chunks**
   - Use a reranker to improve precision.
5. **Generate answers with citations**
   - Include source snippets in responses.
6. **Evaluate RAG**
   - Measure recall@k, citation support, and abstention.

### Outputs
- Scripts: `rag/index.py`, `rag/retrieve.py`, `rag/cite.py`
- RAG evaluation report
- Demo queries with citations

---

## Phase 7 — Multimodal Reasoning (Qwen3-VL)

**Goal:** Add vision grounding to the system.

### Steps
1. **Set up vision inference**
   - Install required vision dependencies and load `Qwen3-VL-8B`.
2. **Prepare image dataset**
   - Collect document screenshots, charts, and UI images.
3. **Run multimodal inference**
   - Test image+text prompts and log results.
4. **Analyze failure modes**
   - Separate OCR errors from reasoning errors.
5. **(Optional) Fine-tune**
   - Fine-tune projector + LoRA on a small dataset.

### Outputs
- Script: `multimodal/vl_infer.py`
- Example image-grounded answers
- Multimodal evaluation notes

---

## Phase 8 — Chain-of-Thought & Self-Verification

**Goal:** Improve reasoning reliability.

### Steps
1. **Implement two-pass decoding**
   - Draft reasoning → self-critique → final answer.
2. **Add self-consistency (optional)**
   - Sample multiple drafts and vote.
3. **Evaluate**
   - Compare accuracy, latency, and failure rates.
4. **Summarize results**
   - Record ablation results and tradeoffs.

### Outputs
- Script: `reasoning/cot_verify.py`
- CoT ablation results

---

## Phase 9 — Hardware-Aware Deployment & Optimization

**Goal:** Show production-grade system thinking.

### Steps
1. **Quantized inference**
   - Benchmark 4-bit and 8-bit modes.
2. **Set up vLLM serving**
   - Configure server with batching and streaming.
3. **Profile KV-cache usage**
   - Measure VRAM vs context length.
4. **Performance testing**
   - Measure throughput and P50/P95 latency.
5. **Cost analysis**
   - Estimate $/1k tokens on L4.

### Outputs
- Script: `serve/vllm_server.sh`
- Performance plots
- Deployment notes

---

## Evaluation & Benchmarks (Cross-Phase)

### Steps
1. **Define benchmark subsets**
   - Reasoning, knowledge, coding, multimodal QA.
2. **Run periodic evaluations**
   - Evaluate after each phase.
3. **Track improvements**
   - Maintain a single benchmark table.
4. **Document results**
   - Keep a summary in `reports/` and the README.

### Outputs
- Benchmark summary tables
- Faithfulness and cost analysis

---

## Final Deliverables

- Clean repo structure with scripts, configs, and reports
- Reproducible instructions in README and REPRODUCE.md
- End-to-end demo and write-up
