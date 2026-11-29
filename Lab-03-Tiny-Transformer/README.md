# Lab 03: Developing a Tiny Transformer Language Model

**Module:** PUSL3205 – Large Language Models and Generative AI  
**Coursework Element:** P1 Practical Portfolio (20%)  
**Student Name:** M G S Herath  
**Execution Environment:** Google Colab (NVIDIA T4 GPU, 16GB VRAM)  

---

## 1. Laboratory Session Overview & Objective
This practical laboratory session focuses on the complete, ground-up implementation of a decoder-only (GPT-style) autoregressive Transformer language model using PyTorch, trained on the **roneneldan/TinyStories** corpus.

### Key Objectives:
- Implement foundational architectural primitives: Token Embeddings, Learnable Positional Embeddings, Scaled Dot-Product Attention, Causal Multi-Head Masking, Pre-Layer Normalization, and Feed-Forward Networks with GELU activations.
- Build an end-to-end self-supervised character-level next-token prediction pipeline.
- Systematically optimize the network using AdamW, linear warmup with cosine annealing schedules, and gradient clipping.
- Evaluate convergence via Cross-Entropy Loss, Bits Per Character (BPC), and Perplexity metrics.
- Perform empirical ablation experiments assessing how depth, head dimensions, and epoch budgets govern language model performance.
- Deploy an interactive story continuation application via Gradio.

---

## 2. Theoretical Architecture & Mathematical Mechanics

The model operates autoregressively, maximizing the sequence log-likelihood over a sequence of $T$ tokens $\mathbf{x} = (x_1, \dots, x_T)$:
$$\mathcal{L}(\mathbf{x}) = \sum_{t=1}^T \log P(x_t \mid x_1, \dots, x_{t-1})$$
