# Final Reflection

**Module:** PUSL 3205 – Large Language Models and Generative AI  
**Student:** M G S Herath 
**Programme:** BSc (Hons) in Data Science  

Completing Labs 01 through 06 in the PUSL 3205 practical portfolio gave me a connected, hands-on view of how language model systems work—starting from classical machine learning and everyday LLM workflows, moving through transformer internals and fine-tuning, and ending with a local RAG pipeline and tool-using AI agents with persistent memory. Each lab addressed limitations I saw earlier and showed how data representation, grounding, memory, and tool execution fit together in practice.

## What I Did, Lab by Lab

| Lab | What I Built / Implemented | What the Results & Runs Showed |
| :--- | :--- | :--- |
| **Lab 01 – Machine Learning** | Classical machine learning classifiers and evaluation experiments on text/tabular data. | Baseline models were fast and straightforward to train, but struggled where word order, context, or subtle phrasing changed meaning. |
| **Lab 02 – LLMs in Everyday Life** | Practical prompt-based workflows for study and daily productivity tasks. | LLMs speeded up brainstorming and drafting, while still requiring human review and verification before relying on outputs. |
| **Lab 03 – Tiny Transformer** | A compact transformer implementation to inspect tokenization, embeddings, attention, and training behaviour. | Watching loss and text generation across training steps made transformer mechanics concrete rather than purely abstract. |
| **Lab 04 – Fine-Tuning** | Domain/task adaptation experiments on a language model with response evaluation. | Fine-tuning shaped response style and task format, but did not automatically guarantee factual accuracy on unseen or out-of-scope questions. |
| **Lab 05 – RAG Pipeline** | A local Retrieval-Augmented Generation workflow (`ingest.py`, `rag_pipeline.py`, `app.py`) in `rag_env` using `qwen3-embedding:0.6b`, ChromaDB, and `llama3.2:3b` via Ollama for course PDFs and uploaded files. | Grounding answers in retrieved chunks with source references improved reliability over ungrounded generation, while chunking and retrieval still shaped which sources were surfaced. |
| **Lab 06 – AI Agents** | Desktop and utility tools (`tools_basic.py`), an interactive tool-calling agent (`calculator_agent.py`), and a SQLite-backed memory agent (`memory_store.py`, `mem_agent.py` with `agent_memory.db`) using `llama3.2:3b` and `PyAutoGUI`. | The agent selected and executed tools across interactive queries and remembered user details across runs when SQLite memory was enabled, whereas `--no-memory` started fresh without prior state. |

## What I Learned

* **Context and Representation Drive Meaning:** Moving from simpler baseline features to attention-based transformers and retrieval-grounded context showed why preserving context is critical for reliable language processing.
* **Training Loss Alone Is Not Enough:** Observing model behaviour across labs showed that adapting style or reducing training loss does not guarantee accurate facts—outputs still need targeted testing and verification.
* **Grounding Anchors Responses in Evidence:** In Lab 5, pairing `qwen3-embedding:0.6b` and ChromaDB with `llama3.2:3b` grounded answers in local documents with source citations instead of relying purely on parametric recall.
* **Tools and Memory Need Clear Boundaries:** In Lab 6, connecting `llama3.2:3b` to OS/GUI tools and SQLite memory (`agent_memory.db`) showed how useful agents can be, and how important clean argument parsing and stateful vs. stateless (`--no-memory`) testing are.
* **Reproducible Engineering Matters:** Keeping environments (`rag_env`), code, screenshots, and Markdown documentation organised made each experiment easier to run, verify, and audit.

## Challenges and How I Handled Them

* **Dependency and Environment Conflicts:** Setting up and running LangChain, Ollama, and agent scripts involved resolving `pydantic` and `xxhash` package compatibility issues. Reinstalling the affected packages cleanly restored a working environment.
* **Tool Argument and Filepath Handling:** Multi-tool testing in `calculator_agent.py` surfaced cases where combined arguments or directory-versus-file paths needed stricter handling. Refining argument parsing and path checks in `calculator_agent.py` resolved those issues cleanly.
* **Keeping Code, Screenshots, and Documentation Aligned:** Ensuring each lab folder had accurate `README.md` documentation, Mermaid diagrams, and verified screenshots (`part-a-calculator-agent.png`, `exercise-1-3.png`, `exercise-4-6.png`, `part-b-no-memory.png`, `part-b-memory.png`) required checking outputs carefully after each run.

## My Own Reflection

* **The lab I found most challenging, and why:** **Lab 06 (AI Agents)** was the most challenging because it combined local LLM tool selection, desktop/file/system actions (`PyAutoGUI` and OS utilities), dependency troubleshooting, and persistent SQLite memory in a single interactive loop.
* **The lab I found most engaging, and why:** **Lab 05 (RAG Pipeline)** and **Lab 06 (AI Agents)** stood out most because seeing a local model retrieve real document context or execute a tool and recall saved memory made each component's role immediately clear.
* **One thing I would do differently:** I would add even stronger input/argument validation across every tool, expand edge-case test queries, and further refine retrieval filtering so only the most relevant context is used.

## How I Could Use This in Future

In my Data Science studies and software projects, I can use these approaches to build local, document-grounded assistants, structured data/workflow tools, and carefully guarded automation scripts—always backed by proper testing, source traceability, and human oversight.

## Generative AI Use and Academic Integrity

All practical runs, screenshots, and portfolio files were completed on my local setup, and AI assistance was used only for debugging support, structural guidance, and refining explanations in line with module guidelines.
