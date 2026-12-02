# LLM Practical Portfolio

**Module:** PUSL 3205 – Large Language Models and Generative AI  
**Author:** Govi Herath (M G S Herath) · [`@GoviHerath`](https://github.com/GoviHerath)  
**Focus:** BSc (Hons) in Data Science · Machine Learning, Transformers, RAG & AI Agents  

---

## Overview

This repository presents my practical laboratory work across **Labs 01 through 06** for **PUSL 3205**. Each lab module is organised into its own directory containing structured implementation files, experimental notebooks/scripts, verification evidence, and technical documentation tracing how language model systems progress from statistical baselines to retrieval-grounded architectures and tool-using agents.

---

## Laboratory Modules

<table width="100%">
  <tr>
    <td width="50%" valign="top">
      <h3><a href="./Lab-01-Machine-Learning">Lab 01 · Machine Learning</a></h3>
      <p><b>Classical Baselines &amp; Error Analysis</b></p>
      <p>Trained and evaluated baseline classifiers on text and tabular data, examining performance metrics and cases where word order or context affects prediction.</p>
      <a href="./Lab-01-Machine-Learning"><img src="https://img.shields.io/badge/Status-Completed-16a34a?style=flat-square" alt="Completed"></a>
      <a href="./Lab-01-Machine-Learning"><img src="https://img.shields.io/badge/Open-Lab%2001-0f172a?style=flat-square" alt="Open Lab 01"></a>
    </td>
    <td width="50%" valign="top">
      <h3><a href="./Lab-02-LLMs-in-Everyday-Life">Lab 02 · LLMs in Everyday Life</a></h3>
      <p><b>Applied Prompting &amp; Workflow Review</b></p>
      <p>Explored structured prompt iteration for study and everyday workflows while evaluating output quality, limitations, and human verification needs.</p>
      <a href="./Lab-02-LLMs-in-Everyday-Life"><img src="https://img.shields.io/badge/Status-Completed-16a34a?style=flat-square" alt="Completed"></a>
      <a href="./Lab-02-LLMs-in-Everyday-Life"><img src="https://img.shields.io/badge/Open-Lab%2002-0f172a?style=flat-square" alt="Open Lab 02"></a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3><a href="./Lab-03-Tiny-Transformer">Lab 03 · Tiny Transformer</a></h3>
      <p><b>Transformer Architecture &amp; Training</b></p>
      <p>Built and experimented with a compact transformer to inspect tokenization, embeddings, attention mechanisms, and training loss dynamics.</p>
      <a href="./Lab-03-Tiny-Transformer"><img src="https://img.shields.io/badge/Status-Completed-16a34a?style=flat-square" alt="Completed"></a>
      <a href="./Lab-03-Tiny-Transformer"><img src="https://img.shields.io/badge/Open-Lab%2003-0f172a?style=flat-square" alt="Open Lab 03"></a>
    </td>
    <td width="50%" valign="top">
      <h3><a href="./Lab-04-Fine-Tuning">Lab 04 · Fine-Tuning</a></h3>
      <p><b>Model Adaptation &amp; Factuality Checks</b></p>
      <p>Practised adapting pretrained language models to target tasks and evaluating style alignment against factual accuracy and out-of-scope behaviour.</p>
      <a href="./Lab-04-Fine-Tuning"><img src="https://img.shields.io/badge/Status-Completed-16a34a?style=flat-square" alt="Completed"></a>
      <a href="./Lab-04-Fine-Tuning"><img src="https://img.shields.io/badge/Open-Lab%2004-0f172a?style=flat-square" alt="Open Lab 04"></a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3><a href="./Lab-05-RAG-Pipeline">Lab 05 · RAG Pipeline</a></h3>
      <p><b>Local Retrieval-Augmented Generation</b></p>
      <p>Implemented a local RAG workflow in <code>rag_env</code> using <code>qwen3-embedding:0.6b</code>, ChromaDB, and <code>llama3.2:3b</code> via Ollama to answer queries grounded in course documents with source citations.</p>
      <a href="./Lab-05-RAG-Pipeline"><img src="https://img.shields.io/badge/Status-Completed-16a34a?style=flat-square" alt="Completed"></a>
      <a href="./Lab-05-RAG-Pipeline"><img src="https://img.shields.io/badge/Open-Lab%2005-0f172a?style=flat-square" alt="Open Lab 05"></a>
    </td>
    <td width="50%" valign="top">
      <h3><a href="./Lab-06-AI-Agents">Lab 06 · AI Agents</a></h3>
      <p><b>Tool Calling, Automation &amp; SQLite Memory</b></p>
      <p>Built <code>tools_basic.py</code>, <code>calculator_agent.py</code>, <code>memory_store.py</code>, and <code>mem_agent.py</code> using <code>llama3.2:3b</code>, <code>PyAutoGUI</code>, and SQLite (<code>agent_memory.db</code>) across interactive and memory comparison runs.</p>
      <a href="./Lab-06-AI-Agents"><img src="https://img.shields.io/badge/Status-Completed-16a34a?style=flat-square" alt="Completed"></a>
      <a href="./Lab-06-AI-Agents"><img src="https://img.shields.io/badge/Open-Lab%2006-0f172a?style=flat-square" alt="Open Lab 06"></a>
    </td>
  </tr>
</table>

---

## Repository Structure

```text
LLM-Practical-Portfolio/
├── Lab-01-Machine-Learning/
│   ├── notebooks/
│   ├── screenshots/
│   └── README.md
├── Lab-02-LLMs-in-Everyday-Life/
│   ├── assets/
│   └── README.md
├── Lab-03-Tiny-Transformer/
│   ├── notebooks/
│   ├── screenshots/
│   └── README.md
├── Lab-04-Fine-Tuning/
│   ├── notebooks/
│   ├── screenshots/
│   └── README.md
├── Lab-05-RAG-Pipeline/
│   ├── app/
│   │   ├── ingest.py
│   │   ├── rag_pipeline.py
│   │   ├── app.py
│   │   ├── data/
│   │   └── requirements.txt
│   ├── screenshots/
│   └── README.md
├── Lab-06-AI-Agents/
│   ├── agent/
│   │   ├── tools_basic.py
│   │   ├── calculator_agent.py
│   │   ├── memory_store.py
│   │   └── mem_agent.py
│   ├── screenshots/
│   │   ├── part-a-calculator-agent.png
│   │   ├── exercise-1-3.png
│   │   ├── exercise-4-6.png
│   │   ├── part-b-no-memory.png
│   │   └── part-b-memory.png
│   └── README.md
├── Final-Reflection.md
└── README.md
