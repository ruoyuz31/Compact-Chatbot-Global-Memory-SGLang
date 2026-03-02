To implement your **Qwen3-8B OmniRAG** with the 10-hour A100 budget, the focus shifts to a high-density "quality" strategy. Because Qwen3-8B is already heavily overtrained, your goal is to **align** its existing knowledge to your specific RAG reasoning architecture rather than teaching it new facts.

---

## 1. The Recommended SFT Dataset Mix

Based on 2026's best practices for Qwen models, I recommend a **"Curriculum" mix** of approximately **20,000–30,000 samples**. This fits perfectly into your 10-hour window while leaving room for evaluation.

| Dataset Name | Source / Type | Focus Area | samples |
| --- | --- | --- | --- |
| **DeepSeek-R1-Distill-Qwen3** | Hugging Face (Distilled) | **Chain-of-Thought (CoT)** reasoning. | 8,000 |
| **RAG-Instruct** | [FreedomIntelligence/RAG-Instruct](https://huggingface.co/papers/2501.00353) | Faithfulness and Doc-Query relationships. | 10,000 |
| **Light-R1 (Stage 2)** | arXiv/Hugging Face | Hard logical/math reasoning "edge cases." | 3,000 |
| **HotpotQA (SFT Subset)** | General RAG | Multi-hop retrieval reasoning. | 5,000 |

### Why these?

* **RAG-Instruct:** This is the current SOTA for teaching models to respect external context. It covers five different RAG paradigms, ensuring your model doesn't just "guess" when the document is present.
* **DeepSeek-R1 Distill:** Qwen3 models respond exceptionally well to "thinking" traces. This teaches your OmniRAG to reflect on the retrieved chunks before generating an answer.

---

## 2. Project Purpose: "The Omni-Verification Engine"

The most innovative purpose for this project is a **"Self-Critiquing RAG Research Assistant."**

**The Concept:**
Instead of a simple "Ask-Retrieve-Answer" bot, your project builds a model that:

1. **Evaluates Retrieval:** "Does this document actually answer the user's question?"
2. **Identifies Conflicts:** "Document A says X, but Document B says Y. I will flag this contradiction."
3. **Cross-Expert Analysis:** Since you mentioned MoE analysis, the model can use its internal MoE routing to "delegate" verification tasks to specific internal heads.

**Value Proposition:**
In 2026, the world is flooded with AI-generated noise. A RAG system that acts as a **Verification Engine**—one that prioritizes accuracy and cites specific conflicts—is significantly more valuable than a generic chatbot.

---

## 3. Execution Roadmap (Phase 1)

1. **Data Pruning:** Use the **Pilot Run** curve-fitting we discussed to select the most "novel" 20k samples from the 40k+ available in RAG-Instruct.
2. **The "Negative" Training:** Ensure at least 10% of your data consists of "I don't know" or "Insufficient information" pairs. This is the #1 way to stop 8B models from hallucinating in RAG.
3. **Quantization Strategy:** Train in **4-bit QLoRA** but save your adapters. For the final RAG deployment, use **FP8 or GGUF** for a balance of speed and precision.

---

**Would you like me to generate the specific Hugging Face `load_dataset` script and a prompt template for the "Verification Engine" logic?**

[Finetune LLMs to teach them ANYTHING with Huggingface and Pytorch](https://www.youtube.com/watch?v=bZcKYiwtw1I)

This video provides a practical, step-by-step tutorial on using Hugging Face and LoRA adapters to teach an LLM specific new behaviors, which is exactly the process you'll follow for your 10-hour SFT phase.