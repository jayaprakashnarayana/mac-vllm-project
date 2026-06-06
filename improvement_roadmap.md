# Local LLM Lab: Roadmap for Future Improvements

This document outlines architectural and feature enhancements you can build on top of your **`mac-vllm-project`** playground to learn advanced local LLM engineering.

---

## 🗺️ Improvement Roadmap

### 1. 🎛️ Inference Controls & System Prompt Editor
Currently, the temperature is hardcoded to `0.7` and there is no way to set a custom System Prompt from the UI.
- **UI Enhancements**: Add a collapsible settings panel in the sidebar containing:
  - **Inference Parameter Sliders**: For `Temperature` (0.0 to 1.5) and `Top-P` (0.0 to 1.0).
  - **Max Tokens Input**: Set limit on response lengths.
  - **System Prompt Input**: A text area to instruct the model (e.g., *"You are an expert Python developer"* or *"Explain concepts simply like I am 5"*).
- **Backend Sync**: Read these values from the UI text fields and pass them inside the `/v1/chat/completions` API payload.

---

### 2. 🗂️ Multi-Model Serving Dashboard (Scaling up to 8B/14B)
Since your **M4 Max has 36 GB of unified memory**, you can comfortably run models much larger than `Qwen2.5-0.5B`.
- **Goal**: Serve and switch between multiple local models dynamically.
- **Models to Add**:
  - `Llama-3-8B-Instruct` (~4.8 GB in 4-bit)
  - `Qwen2.5-7B-Instruct` (~4.3 GB in 4-bit)
  - `Qwen2.5-14B-Instruct` (~8.5 GB in 4-bit)
- **Implementation**:
  - Place downloaded models in a `./models/` directory.
  - Add a dropdown selector in the Chat UI.
  - Expose a `/v1/load_model` endpoint in `chat_server.py` that unloads the current model from memory (garbage collect/release Metal cache) and loads the new model on the fly.

---

### 3. 💾 Chat History Persistence (Local SQLite)
Right now, clearing the chat deletes the conversation forever, and reloading the page wipes active state.
- **Goal**: Implement chat sessions like Claude.ai.
- **Implementation**:
  - Add a lightweight **SQLite database** on the backend using Python's native `sqlite3`.
  - Create tables for `conversations` (id, title, created_at) and `messages` (id, conversation_id, role, content, timestamp, generation_speed).
  - Expose API endpoints: `GET /v1/chats` (list history), `GET /v1/chats/{id}` (load chat), and `POST /v1/chats` (create/update chat).
  - List previous conversations in the sidebar so you can switch between them.

---

### 4. 📈 Real-Time Hardware Resource Monitor
Apple Silicon Unified Memory is shared between the CPU, GPU, and neural engines. Visualizing memory pressure while generating tokens is extremely educational.
- **Goal**: Display live system metrics.
- **Implementation**:
  - Expose a `GET /v1/system/stats` endpoint that reads CPU load, active memory pressure, and swap usage using `psutil`.
  - Use macOS powermetrics command or `sysctl` bindings to capture GPU memory and active wattage.
  - Build a mini-dashboard in the sidebar showing a live gauge or percentage bar (e.g., *"RAM: 24.2 / 36.0 GB"*).

---

### 5. 📚 Local Document RAG (Retrieval-Augmented Generation)
Connect your local model to your own files entirely offline.
- **Goal**: Chat with a PDF, text, or markdown file.
- **Implementation**:
  - Add a file uploader button in the Chat UI.
  - On upload, split the document text into chunks and generate vector embeddings using a lightweight local embedding model running on MLX (such as `mlx-embeddings` or `nomic-embed-text`).
  - Store embeddings in a local vector database (like `ChromaDB` or `Faiss`).
  - When a user asks a question, retrieve the top-k relevant snippets, inject them into the model's prompt context, and stream the retrieved answer.

---

### 6. ⚖️ Quantization Side-by-Side Playground
Directly compare the speed vs. quality tradeoffs of different quantization bit widths.
- **Goal**: Compare base FP16 vs. 8-bit vs. 4-bit outputs.
- **Implementation**:
  - Build a split-screen layout option in the UI.
  - Submit the same prompt to two served models simultaneously.
  - Display their tokens-per-second, memory consumption, and final outputs side-by-side to visually inspect quantization degradation.
