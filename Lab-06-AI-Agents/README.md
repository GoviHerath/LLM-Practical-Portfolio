# Lab 06: Building a Tool-Using AI Agent with Ollama

**Module:** PUSL 3205 – Large Language Models and Generative AI  
**Code:** [`agent/`](agent/) (`tools_basic.py`, `calculator_agent.py`, `memory_store.py`, `mem_agent.py`)  
**Screenshots:** [`screenshots/`](screenshots/)

---

## Laboratory Session

**Lab 06 – Tool-Using AI Agents & Memory**  
Built tool-using desktop and memory-enabled agents powered by a local LLM (`llama3.2:3b` via Ollama), combining tool selection and execution with conversational context and persistent SQLite storage (`agent_memory.db`).

---

## Tasks and Implementation

### How the Agent Loop Works
1. **Receive Request:** Takes the user's prompt and active system instructions.
2. **Select Tool & Arguments:** Calls `llama3.2:3b` (`temperature=0`) to pick the matching tool and arguments.
3. **Execute Tool:** Runs Python functions (`subprocess`, `pyautogui`, `os`, `platform`, `sqlite3`) and captures the output.
4. **Return Result:** Prints the tool result and completes the response.

```mermaid
flowchart TD
    Prompt["User Input / Task Query"] --> Context["Context Assembler (System Instructions + Memory)"]
    Context --> AgentCore["Local LLM Reasoning Engine (Llama 3.2 3B)"]
    AgentCore -->|"Tool invocation required"| Executor["Action Executor (OS / GUI / Memory Tools)"]
    Executor -->|"Observation / Tool output"| AgentCore
    AgentCore -->|"Task complete"| Output["Final Synthesized Response"]
```

### Steps

| # | Step | What was done |
| :-: | :--- | :--- |
| 1 | Environment & Packages | Activated `rag_env` and installed `pyautogui` and `pygetwindow`. |
| 2 | Basic & Desktop Tools (`tools_basic.py`) | Implemented `open_calculator`, `get_current_datetime`, `open_notepad_and_write`, `find_files`, `create_text_file`, and `get_system_info`. |
| 3 | Calculator & Multi-Tool Agent (`calculator_agent.py`) | Built the tool-calling loop with safe argument parsing and `--interactive` mode. |
| 4 | Memory Agent (`memory_store.py`, `mem_agent.py`) | Added SQLite persistence (`agent_memory.db`) and `--no-memory` mode to compare stateful recall against stateless runs. |

### How to Run

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
C:\Users\Sandu\Desktop\Lab-05-RAG-Pipeline\app\rag_env\Scripts\Activate.ps1
cd C:\Users\Sandu\Desktop\Lab-06-AI-Agents\agent

python calculator_agent.py
python calculator_agent.py --interactive

python mem_agent.py --no-memory
python mem_agent.py
```

---

## Results and Evidence

### Part A – Calculator Agent
Ran `python calculator_agent.py` for `"perform 7*4"`; the agent selected `open_calculator`, opened Windows Calculator, typed `7*4`, and displayed `28`.

![Part A Calculator](screenshots/part-a-calculator-agent.png)

### Exercise – Multiple Tools (Queries 1–3)
Tested interactive queries for calculation (`25*4` → `100`), current date/time, and opening Notepad with text (`Hello Students`).

![Exercise 1 to 3](screenshots/exercise-1-3.png)

### Exercise – Multiple Tools (Queries 4–6)
Tested `.pdf` file search on `C:\Users\Sandu\Desktop`, creating `test.txt` with `Hello World`, and reading system specifications.

![Exercise 4 to 6](screenshots/exercise-4-6.png)

### Part B – Agent with Memory (`--no-memory` vs. Memory Enabled)
- **Without memory (`--no-memory`):** Asking `"What is my name?"` returned no stored name.
- **With memory:** Saving `"My name is Govi"` stored the fact in SQLite so `"What is my name?"` recalled `"You are Govi."`

![Part B No Memory](screenshots/part-b-no-memory.png)  
![Part B With Memory](screenshots/part-b-memory.png)

---

## Observations, Limitations, and Challenges

- **Tool Name & Argument Formatting:** Small local models sometimes append parameter names like `open_calculator(expression)` or pass comma-separated strings, so normalizing tool names and splitting arguments cleanly prevents `Unknown tool` or path errors.
- **Dependency Compatibility:** Installing packages in an existing environment required resolving `pydantic`/`pydantic-core` and `xxhash` version mismatches before running LangChain + Ollama scripts.
- **UI Automation Sensitivity:** GUI typing with `pyautogui` relies on window focus and short startup delays (`time.sleep`), and persistent memory only stores facts matching the implemented rules.

---

## Learning Outcomes

- Understood how an LLM agent selects tools, passes arguments, executes actions, and returns tool results.
- Implemented desktop automation and file/system tools in Python connected to a local Ollama model (`llama3.2:3b`).
- Compared stateless (`--no-memory`) behavior with persistent SQLite memory (`agent_memory.db`).
