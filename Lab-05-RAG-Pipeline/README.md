# Lab 05: Retrieval-Augmented Generation (RAG) Pipeline

**Course Module:** PUSL 3205 – Large Language Models and Generative AI  
**Repository:** [GoviHerath / LLM-Practical-Portfolio](https://github.com/GoviHerath/LLM-Practical-Portfolio) → [Lab-05-RAG-Pipeline](https://github.com/GoviHerath/LLM-Practical-Portfolio/tree/main/Lab-05-RAG-Pipeline)  
**Environment:** Python 3.12 (`rag_env`), Windows PowerShell, Local Ollama Runtime

---

## 1. Executive Summary & Architectural Overview

This lab implements a fully local **Retrieval-Augmented Generation (RAG)** knowledge assistant for university course materials (`Week 1.pdf` and `Week 2.pdf`), with runtime support for uploading additional documents (`Lab sheet 3.pdf`, PDF/DOCX/TXT) in the web interface.

### Design Rationale & Grounding Strategy
- **Local Privacy & Zero External API Dependency:** Both embeddings (`qwen3-embedding:0.6b`) and chat generation (`llama3.2:3b`) run locally via **Ollama**, ensuring full control over data, latency, and reproducibility.
- **Strict Context Grounding (`temperature=0`):** The generation prompt instructs the assistant to answer strictly from retrieved context chunks and explicitly state when information is missing (`I could not find this in the provided documents.`), reducing hallucination risk on academic queries.
- **Source Traceability:** Both the CLI assistant and Streamlit application surface retrieved document filenames and 1-indexed page numbers alongside generated responses.

---

## 2. Repository & Project Structure

```text
Lab-05-RAG-Pipeline/
├── app/
│   ├── documents/              # Course PDFs (Week 1.pdf, Week 2.pdf)
│   ├── chroma_db/              # Local persistent vector index (generated at runtime)
│   ├── ingest.py               # Document loader, recursive chunker, and ChromaDB indexer
│   ├── rag_pipeline.py         # Interactive CLI RAG assistant with source citations
│   └── app.py                  # Streamlit web application (chat + sidebar file ingestion)
├── screenshots/
│   ├── 01-ollama-list.png
│   ├── 02-chromadb-check.png
│   ├── 03-ingest-output.png
│   ├── 04-cli-chat.png
│   ├── 05-streamlit-chat.png
│   └── 06-streamlit-pdf-upload.png
└── README.md
```

---

## 3. Component Breakdown

| Component | Role | Key Technical Details |
| :--- | :--- | :--- |
| [ingest.py](https://github.com/GoviHerath/LLM-Practical-Portfolio/blob/main/Lab-05-RAG-Pipeline/app/ingest.py) | Offline/batch indexing pipeline | Loads documents from `app/documents/`, splits text into overlapping chunks, computes embeddings via `qwen3-embedding:0.6b`, and persists vectors into `chroma_db/`. |
| [rag_pipeline.py](https://github.com/GoviHerath/LLM-Practical-Portfolio/blob/main/Lab-05-RAG-Pipeline/app/rag_pipeline.py) | Command-line conversational interface | Connects to persisted `Chroma` store, retrieves top-`k` (`k=4`) relevant chunks, queries `llama3.2:3b` (`temperature=0`), and prints answers with source file and page metadata. |
| [app.py](https://github.com/GoviHerath/LLM-Practical-Portfolio/blob/main/Lab-05-RAG-Pipeline/app/app.py) | Interactive web UI (`Streamlit`) | Provides multi-turn chat (`st.chat_message`, `st.chat_input`, `st.session_state`), cached vector/LLM resources, and a sidebar uploader (`PDF`, `DOCX`, `TXT`) that chunks and appends new files directly into ChromaDB. |
| [screenshots/](https://github.com/GoviHerath/LLM-Practical-Portfolio/tree/main/Lab-05-RAG-Pipeline/screenshots) | Execution & verification evidence | Captures environment checks, ingestion output, CLI Q&A, Streamlit chat, and dynamic document upload. |

---

## 4. Setup & Step-by-Step Execution Guide

### Step 1: Activate Virtual Environment (`rag_env`)
```powershell
cd C:\Users\Sandu\Desktop\Lab-05-RAG-Pipeline\app
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\rag_env\Scripts\Activate.ps1
```

### Step 2: Verify Local Ollama Models
```powershell
ollama pull qwen3-embedding:0.6b
ollama pull llama3.2:3b
ollama list
```

### Step 3: Ingest Course Documents (`Week 1.pdf` & `Week 2.pdf`)
Place course PDFs inside `app/documents/` and run:
```powershell
python ingest.py
```

### Step 4: Run CLI RAG Assistant
```powershell
python rag_pipeline.py
```
Type `exit` when finished testing queries in the terminal.

### Step 5: Run Streamlit Web Application
```powershell
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in the browser to ask questions or upload additional documents from the sidebar.

---

## 5. Verification & Experimental Observations

- [01-ollama-list.png](https://github.com/GoviHerath/LLM-Practical-Portfolio/blob/main/Lab-05-RAG-Pipeline/screenshots/01-ollama-list.png) — **Ollama Model Inventory:** Confirms local availability of `qwen3-embedding:0.6b` and `llama3.2:3b` in the Ollama model registry.
- [02-chromadb-check.png](https://github.com/GoviHerath/LLM-Practical-Portfolio/blob/main/Lab-05-RAG-Pipeline/screenshots/02-chromadb-check.png) — **ChromaDB Environment Check:** Verifies `chromadb` imports cleanly inside the active `rag_env` environment.
- [03-ingest-output.png](https://github.com/GoviHerath/LLM-Practical-Portfolio/blob/main/Lab-05-RAG-Pipeline/screenshots/03-ingest-output.png) — **Document Ingestion & Chunking:** Shows `ingest.py` loading `app/documents/` (`68` document pages/sections across `Week 1.pdf` and `Week 2.pdf`), producing `57` text chunks, and updating `ChromaDB`.
- [04-cli-chat.png](https://github.com/GoviHerath/LLM-Practical-Portfolio/blob/main/Lab-05-RAG-Pipeline/screenshots/04-cli-chat.png) — **CLI Retrieval & Grounded Generation:** Demonstrates CLI queries (including *"What is tokenization?"* and *"What is self-attention?"*) returning context-grounded explanations along with cited source PDFs and page numbers.
- [05-streamlit-chat.png](https://github.com/GoviHerath/LLM-Practical-Portfolio/blob/main/Lab-05-RAG-Pipeline/screenshots/05-streamlit-chat.png) — **Streamlit Web Chat Interface:** Verifies end-to-end question answering in the browser UI (such as explaining self-attention with `Q`, `K`, and `V` matrices and advantages over RNNs).
- [06-streamlit-pdf-upload.png](https://github.com/GoviHerath/LLM-Practical-Portfolio/blob/main/Lab-05-RAG-Pipeline/screenshots/06-streamlit-pdf-upload.png) — **Dynamic Document Upload & Indexing:** Demonstrates uploading an additional file (`Lab sheet 3.pdf`) via the Streamlit sidebar and indexing new chunks (`Added 2 chunks from Lab sheet 3.pdf!`) into the active vector store.

---

## 6. Key Engineering Takeaways & Limitations

- **Chunking vs. Granularity Trade-off:** Splitting documents into chunks balances context completeness against retrieval precision; tuning `chunk_size` and `chunk_overlap` directly affects which passages are retrieved for specific definitions or formulas.
- **Deprecations & Local Hardware Constraints:** `langchain-community` emits deprecation warnings in favor of standalone integration packages, and first-time model loading/embedding on CPU/local memory introduces noticeable startup latency before subsequent queries speed up.
- **Scope of Evidence:** Answers are constrained to the indexed course files and any files uploaded during a session rather than live web search.
