# Lab 05: RAG Pipeline – University Knowledge Assistant

**Module:** PUSL 3205 – Large Language Models and Generative AI  
**Code:** [`app/`](https://github.com/GoviHerath/LLM-Practical-Portfolio/tree/main/Lab-05-RAG-Pipeline/app) (`ingest.py`, `rag_pipeline.py`, `app.py`)  
**Screenshots:** [`screenshots/`](https://github.com/GoviHerath/LLM-Practical-Portfolio/tree/main/Lab-05-RAG-Pipeline/screenshots)

---

## Laboratory Session

**Lab 05 – Retrieval-Augmented Generation (RAG) Pipeline**  
A local Retrieval-Augmented Generation workflow built with Python 3.12 (`rag_env`), LangChain, ChromaDB, Streamlit, and Ollama (`llama3.2:3b` and `qwen3-embedding:0.6b`) to answer questions grounded in course PDFs (`Week 1.pdf` and `Week 2.pdf`) and dynamically uploaded documents (`Lab sheet 3.pdf`).

---

## Tasks and Implementation

```mermaid
graph TD
    classDef stage fill:#f8fafc,stroke:#334155,stroke-width:1.5px,color:#0f172a;
    classDef storage fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0369a1;
    classDef core fill:#f1f5f9,stroke:#475569,stroke-width:1.5px,color:#1e293b;

    subgraph Phase1["1. Local Ingestion & Vectorization (ingest.py)"]
        RawDocs["Academic Materials<br/>(Week 1.pdf, Week 2.pdf, Dynamic Uploads)"]:::stage
        PreProcess["PyMuPDF Document Parser<br/>& Character-Level Text Splitter"]:::stage
        EmbedCompute["Dense Vector Encoding<br/>(qwen3-embedding:0.6b via Ollama)"]:::stage
        RawDocs --> PreProcess --> EmbedCompute
    end

    ChromaDB[("Persistent Vector Index<br/>ChromaDB Local Storage")]:::storage
    EmbedCompute -->|Store Embeddings & Metadata| ChromaDB

    subgraph Phase2["2. Interactive Inference & Synthesis (rag_pipeline.py / app.py)"]
        Client["Student Query Interface<br/>(Streamlit Web UI / CLI)"]:::stage
        VectorSearch["Similarity Search &<br/>Source Document Retrieval"]:::stage
        Augment["System Context Builder<br/>(Grounded Chunks + Prompt)"]:::stage
        LLMEngine["Local LLM Generation<br/>(llama3.2:3b @ temperature=0)"]:::stage
        Output["Cited Knowledge Response<br/>(Answers + File Source References)"]:::stage

        Client --> VectorSearch
        ChromaDB -.->|Extract Top-K Context| VectorSearch
        VectorSearch --> Augment
        Augment --> LLMEngine
        LLMEngine --> Output
    end
```

### Steps

| # | Step | What was done |
| :-: | :--- | :--- |
| 1 | Python environment | Created virtual environment `rag_env` with Python 3.12 inside `Lab-05-RAG-Pipeline\app`. |
| 2 | Install libraries | Installed `langchain`, `langchain-community`, `langchain-ollama`, `langchain-chroma`, `chromadb`, `streamlit`, `pymupdf`, `python-docx`, `sentence-transformers`, and `python-dotenv`. |
| 3 | Check ChromaDB | Verified ChromaDB import in the virtual environment (`ChromaDB installed successfully`). |
| 4 | Save dependencies | Exported installed packages to `requirements.txt`. |
| 5 | Pull Ollama models | Downloaded `qwen3-embedding:0.6b` (embeddings) and `llama3.2:3b` (chat LLM) and checked with `ollama list`. |
| 6 | Ingestion (`ingest.py`) | Loaded `Week 1.pdf` and `Week 2.pdf` from `app/documents/`, split into text chunks, embedded with `qwen3-embedding:0.6b`, and stored in `chroma_db/`. |
| 7 | CLI RAG pipeline (`rag_pipeline.py`) | Retrieved top-`k` (`k=4`) chunks from ChromaDB, sent grounded context with `temperature=0` to `llama3.2:3b`, and printed answers with source file and page citations. |
| 8 | Streamlit web app (`app.py`) | Built an interactive chat interface with a sidebar uploader supporting PDF, DOCX, and TXT files to index additional documents into ChromaDB on the fly. |

### Key Settings & Grounding Rules
- **Chunking:** `chunk_size = 1000`, `chunk_overlap = 150`
- **Retrieval:** `top-k = 4` similarity search from `chroma_db/`
- **Generation:** `llama3.2:3b` with `temperature = 0`, instructed to answer strictly from provided context and respond *"I could not find this in the provided documents."* if not present.

### How to Run

```powershell
cd C:\Users\Sandu\Desktop\Lab-05-RAG-Pipeline\app
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\rag_env\Scripts\Activate.ps1

ollama pull qwen3-embedding:0.6b
ollama pull llama3.2:3b

python ingest.py
python rag_pipeline.py
streamlit run app.py
```

---

## Results and Evidence

### Environment and Ollama Models
Local models `qwen3-embedding:0.6b` and `llama3.2:3b` were pulled via Ollama and verified with `ollama list`.

![Ollama Models List](screenshots/01-ollama-list.png)

### ChromaDB Check
ChromaDB installation was verified inside the `rag_env` environment.

![ChromaDB Check](screenshots/02-chromadb-check.png)

### Document Ingestion
`ingest.py` loaded `Week 1.pdf` and `Week 2.pdf` from `app/documents/` (**68** document pages/sections), created **57** text chunks, and updated ChromaDB.

![Ingest Output](screenshots/03-ingest-output.png)

### Command-Line RAG Pipeline (`rag_pipeline.py`)
Tested interactive CLI queries (such as *"What is tokenization?"* and *"What is self-attention?"*) and verified grounded answers along with retrieved PDF filenames and page numbers.

![CLI Chat](screenshots/04-cli-chat.png)

### Streamlit Chat Window (`app.py`)
Verified conversational Q&A in the browser UI (`http://localhost:8501`), including a detailed explanation of self-attention (`Q`, `K`, and `V` matrices and advantages over RNNs).

![Streamlit Chat](screenshots/05-streamlit-chat.png)

### Uploading an Additional PDF in Streamlit
Uploaded `Lab sheet 3.pdf` via the sidebar uploader and ingested it into the vector store (`Added 2 chunks from Lab sheet 3.pdf!`).

![Streamlit PDF Upload](screenshots/06-streamlit-pdf-upload.png)

---

## Observations, Limitations, and Challenges

- **Grounded Answers vs. Missing Context:** Using retrieved context in the prompt with `temperature=0` keeps responses aligned with course material and encourages explicit refusal when facts are absent rather than guessing.
- **Top-`k` Retrieval Noise:** Returning a fixed `top-k = 4` can include loosely related pages alongside the most relevant passage, so reviewing cited page numbers remains important.
- **First-Run & Local Inference Latency:** Initial model loading and embedding/generation on local hardware/CPU takes extra time on the first run before subsequent interactions feel smoother, and `langchain-community` shows deprecation warnings as standalone integration packages are adopted.

---

## Learning Outcomes

- Understood how a RAG pipeline connects document loading, chunking, embedding generation, vector storage (`ChromaDB`), top-`k` retrieval, and grounded LLM generation (`Ollama` + `LangChain`).
- Gained practical experience running both an embedding model (`qwen3-embedding:0.6b`) and a chat model (`llama3.2:3b`) locally without external paid APIs.
- Built both a CLI assistant (`rag_pipeline.py`) and a Streamlit web app (`app.py`) supporting dynamic file uploads (`PDF`, `DOCX`, `TXT`) and source citations.
