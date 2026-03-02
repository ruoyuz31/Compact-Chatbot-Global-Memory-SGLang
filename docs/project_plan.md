# Project Plan: Building a Local LLM Agent with Persistent Memory

---

### ( ✅ 02/26/2026 ) **Phase 0: Enable SGLang on Colab** 
* **Goal:** Get the SGLang environment set up on Colab with the `Qwen3-8B` model.
  * ( ✅ 02/26/2026 ) **Action 1:** Load the model with SGLang using Colab's GPU runtime and ensure it can generate responses. 
  * ( ✅ 02/26/2026 ) **Action 2:** Run the model with OpenAI's API and print the reasoning content. 
* **Milestone:** You have a Colab notebook where you can send a prompt to `Qwen3-8B` and see both the reasoning steps and the final answer in the output.
* **Output File:** `phase0_qwen3_sglang.ipynb`


---

### ( ✅ 02/26/2026 ) **Phase 1: The Baseline Chatbot (CoT + Current Context)**

* **Goal:** Get the model talking, thinking, and remembering the current conversation loop.
  * ( ✅ 02/26/2026 ) **Action 1:** Save all the thinking content and responses in a local variable (e.g., `conversation_history`) with the best format for qwen3 models. This will be the "working memory" for the current session.
  * ( ✅ 02/26/2026 ) **Action 2:** Implement a "sliding window" context. The prompt will hold the *System Prompt* + *User/Assistant pairs* for the current active session. When the conversation exceeds the model's context window, we drop the oldest messages but keep them in `conversation_history`.
* **Milestone:** You can ask it a logic puzzle, it outputs its thought process, gives an answer, and remembers what you asked two messages ago.
* **Output File:** `phase1_qwen3_baseline_chatbot.ipynb`
* **Implementation Details:**
  * Conversation history follows Qwen3 best practices: only final answers stored (NO thinking content in history)
  * Dual storage: `conversation_history` (model context) + `full_session_log` (complete record with thinking)
  * Configurable sliding window via `MAX_HISTORY_TURNS` parameter
  * Helper functions: `show_conversation_history()`, `show_full_session_log()`, `get_stats()`, `clear_conversation()`
  * Text wrapping for clean output display
  * Successfully tested: Multi-turn conversations, context memory, sliding window trimming

---

### **Phase 2: Persistent Naive Storage (Full Chat Save)**

* **Goal:** Stop losing the conversation when you close the script.
  * **Action 1:** Implement a local database. For simplicity, use **SQLite** or even local JSON lines (`.jsonl`).
  * **Action 2:** Create an `end_session()` function. When you type `/exit`, the script takes the entire transcript of Phase 1 and dumps it into the database with a `session_id` and `timestamp`.
* **Milestone:** You can view a folder filled with logs of all your past conversations.

---

### **Phase 3: Ephemeral RAG (Retrieving Past Full Chats)**

* **Goal:** Give the model access to past sessions without overflowing its context window.

* **Action 1:** Introduce a local Vector Database (**LanceDB** or **ChromaDB**).
* **Action 2:** Introduce an embedding model (e.g., `GTE-Qwen2-1.5B`).
* **Action 3:** When a session ends (Phase 2), chunk the full chat text, embed the chunks, and save them to the Vector DB.
* **Action 4:** **The RAG Loop:** When you start a *new* chat and send a message, embed your message, search the Vector DB for the top 3 most relevant past chunks, and inject them into the system prompt: `[Context from past chats: ...]`.
* **Milestone:** You ask, "What did we talk about last week?" and the model successfully retrieves the raw text of that conversation.

---

### **Phase 4: Semantic Memory Archiver (The Brain Upgrade)**

* **Goal:** Move from "saving everything" to "saving what matters." This is the core of your project.*

* **Action 1:** Build the **Archiver Prompt**. When a session ends, instead of chunking the raw text, feed the transcript back to Qwen3 with a prompt: *"Summarize this conversation. Extract only core facts, user preferences, and technical decisions. Discard small talk."*
* **Action 2:** Embed and save *only* this summarized "Fact/Memory" into the Vector DB.
* **Action 3:** Update the RAG pipeline. Now, when it retrieves data, it retrieves high-density facts (e.g., *"User prefers Python over JS"*) rather than raw dialogue.
* **Milestone:** The agent demonstrates long-term memory without hallucinations or bloated context.

---

### **Phase 5: External Knowledge Integration (Dual-RAG)**

* **Goal:** The agent should know about you (Phase 4) AND external facts (Documents).

* **Action 1:** Create a second collection in your Vector DB called `knowledge_base`.
* **Action 2:** Write a simple ingestion script that reads local PDFs, Markdown files, or codebases, embeds them, and stores them in `knowledge_base`.
* **Action 3:** **Dual Retrieval:** When you ask a question, the system queries *both* databases.
* **Prompt Update:** `[Your Memories: ...] [Reference Docs: ...]`. The CoT process will naturally weigh your past preferences against the factual documents.

---

### **Phase 6: Fine-Tuning (SFT / RLHF) for Memory Mastery**

*Goal: Base Qwen3 might struggle to perfectly format summaries or might ignore retrieved memories. We train it to be an expert at its specific job.*

* **Action 1:** Generate or download data from **MemoryBank** or **MSC**. Format it into instruction pairs demonstrating how to update and retrieve memory.
* **Action 2:** Use **Unsloth** (via Colab or local GPU) to run a Supervised Fine-Tuning (SFT) pass using LoRA adapters.
* **Action 3 (Optional):** Use DPO (Direct Preference Optimization) if you want to teach it to prefer concise memory updates over verbose ones.
* **Action 4:** Merge the LoRA adapter back into your local model.
* **Milestone:** The model naturally decides *when* to search memory and extracts facts perfectly without needing heavy prompting.

---

### **Phase 7: Software Tool Use (The Agentic Leap)**

*Goal: Turn the chatbot into an active agent that can *do* things on your computer.*

* **Action 1:** Integrate **MCP (Model Context Protocol)** or native Function Calling.
* **Action 2:** Give the model access to local tools: `read_file`, `write_file`, `run_terminal_command`.
* **Action 3:** Upgrade the memory retrieval. Instead of *passive* RAG (where the script searches for the model), give the model a `search_memory` tool. Let the model's CoT decide: *"I don't remember this. Let me call `search_memory('project setup')`."*
* **Milestone:** You can say, "Based on the script we wrote last week, create a new file that does X," and the agent will independently search its memory, find the context, write the code, and save the file.

---

### **Phase 8 (Bonus): UI and Polish**

* **Action:** Wrap the backend logic in a sleek local UI using **Gradio**, **Streamlit**, or a lightweight Next.js frontend to make chatting and managing the Vector DB visually intuitive.

---

### **Where do we begin?**

To start **Phase 1**, we need to get your inference engine running.

1. Are you on Mac (M-series chips), Windows, or Linux?
2. Do you have a dedicated GPU (like an RTX 3090/4090), or will we be running this strictly on CPU/unified memory?

Once you tell me your hardware, I will write the **exact Python code and setup commands** for Phase 1!