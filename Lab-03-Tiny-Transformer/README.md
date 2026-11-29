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
```text
                     Input Sequence (Batch, Time)
                                   │
                    ┌──────────────┴──────────────┐
                    ▼                             ▼
            Token Embedding             Positional Embedding
          (Vocab, Dimension)              (Block, Dimension)
                    └──────────────┬──────────────┘
                                   ▼
                              Dropout
                                   │
                    ┌──────────────┴──────────────┐
                    │    Transformer Block × N    │
                    │  ┌───────────────────────┐  │
                    │  │ Layer Normalization   │  │
                    │  │           ▼           │  │
                    │  │ Causal Self-Attention │  │
                    │  └───────────┬───────────┘  │
                    │              ▼ (+) Residual │
                    │  ┌───────────────────────┐  │
                    │  │ Layer Normalization   │  │
                    │  │           ▼           │  │
                    │  │ Feed-Forward (GELU)   │  │
                    │  └───────────┬───────────┘  │
                    │              ▼ (+) Residual │
                    └──────────────┬──────────────┘
                                   ▼
                       Final Layer Normalization
                                   ▼
                     Linear Language Model Head
                       (Weight Tying with Emb)
                                   ▼
                         Logits (Batch, Time, Vocab)
```




### Core Equations:
1. **Scaled Dot-Product Attention with Causal Mask:**
   $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + M\right) V$$
   Where $M_{ij} = 0$ for $i \ge j$, and $M_{ij} = -\infty$ for $i < j$, strictly preventing backward information leakage.
2. **Weight Tying:**
   The output linear classification weights are tied to the input embedding matrix ($W_{\text{lm\_head}} = W_{\text{token\_emb}}$), reducing overall parameter overhead while improving generalization on small vocabularies.
3. **Loss & Perplexity Formulation:**
   $$\mathcal{L}_{\text{CE}} = -\frac{1}{T}\sum_{t=1}^T \log P(x_t \mid x_{<t})$$
   $$\text{Perplexity} = \exp(\mathcal{L}_{\text{CE}}), \quad \text{BPC} = \frac{\mathcal{L}_{\text{CE}}}{\ln 2}$$

---

## 3. Tasks and Implementation Details

| Step | Task | Implementation Methodology |
|---|---|---|
| **1** | **Load the Dataset** | Streamed `roneneldan/TinyStories` from Hugging Face Hub (6,000 train, 600 validation stories). Computed corpus descriptive statistics and generated sequence length distributions. |
| **2** | **Preprocess the Text** | Implemented a character-level tokenizer with vocabulary size $V=69$ (including custom `<EOS>` sentinel `\x03`), mapping rare characters to spaces. |
| **3** | **Preparing Training Data** | Built autoregressive sliding sequence batches ($B=64, T=128$) where target sequences are offset by $+1$ position ($y_t = x_{t+1}$). |
| **4** | **Transformer Architecture** | Constructed modular PyTorch classes: `CausalSelfAttention`, `FeedForward`, `TransformerBlock`, and `TinyStoriesGPT` incorporating Pre-LN and GELU activations. |
| **5** | **Initialize the Model** | Initialized weights with $\mathcal{N}(0, 0.02)$ and residual projection scaling ($\sigma = \frac{0.02}{\sqrt{2 \cdot N_{\text{layer}}}}$). Configured AdamW optimizer ($\beta_1=0.9, \beta_2=0.98, \lambda=0.01$). |
| **6** | **Train the Model** | Trained using cross-entropy loss, gradient clipping (norm 1.0), and a linear warmup-cosine decay schedule across 10 epochs. |
| **7** | **Monitor Training** | Logged epoch-level train/validation losses and generated convergence curves saved in `results/loss_curves.png`. |
| **8** | **Evaluate the Model** | Computed final validation loss, perplexity, and Bits Per Character (BPC), exported to `results/metrics.json`. |
| **9** | **Generate Stories** | Implemented multinomial sampling governed by temperature ($T \in [0.2, 1.4]$) and Top-$k$ truncation ($k=40$). |
| **10** | **Model Settings Ablation** | Executed 7 controlled ablation runs exploring depth (1, 2, 4 layers), attention heads (1, 4, 8 heads), and epoch horizons (2, 8 epochs). |
| **11** | **Save Model & UI** | Serialized model checkpoint to `tinystories_gpt.pt` and deployed an interactive Gradio web application for real-time generation. |

---

## 4. Results and Empirical Evidence

### Corpus & Tokenizer Summary:
- **Corpus Size:** 6,000 Training Stories | 600 Validation Stories
- **Character Count:** Mean = 836.60 chars | Min = 253.0 | Max = 4123.0
- **Word Count:** Mean = 162.50 words | Min = 48.0 | Max = 837.0
- **Total Token Stream:** 5,025,596 train tokens | 485,963 validation tokens
- **Vocabulary Size:** 69 unique tokens

### Baseline Model Training Performance:
- **Total Trainable Parameters:** 818,560
- **Initial Loss:** 4.2341 (Theoretical random guessing $\ln(69) \approx 4.2341$)
- **Final Training Loss:** 1.2315
- **Final Validation Loss:** 1.2026
- **Final Validation Perplexity:** **3.337** (Substantial drop from uniform baseline of 69.0)
- **Validation Bits Per Character (BPC):** 1.738
- **Total Training Duration:** 0.95 minutes (57 seconds on NVIDIA T4 GPU)

### Epoch Progression:
| Epoch | Train Loss | Val Loss | Val Perplexity | Step Time |
|---|---|---|---|---|
| 01 | 2.7214 | 2.2701 | 9.68 | 6s |
| 02 | 2.1882 | 1.9495 | 7.03 | 11s |
| 03 | 1.9242 | 1.6692 | 5.31 | 17s |
| 04 | 1.7218 | 1.4866 | 4.42 | 23s |
| 05 | 1.5908 | 1.3893 | 4.01 | 28s |
| 06 | 1.5024 | 1.3157 | 3.73 | 34s |
| 07 | 1.4416 | 1.2721 | 3.57 | 40s |
| 08 | 1.3964 | 1.2421 | 3.46 | 46s |
| 09 | 1.3683 | 1.2167 | 3.38 | 52s |
| 10 | 1.3506 | 1.2026 | 3.33 | 57s |

### Qualitative Model Generations:
- **Prompt:** `"Once upon a time"` (Temp = 0.8, Top-$k$ = 40):
  > *"Once upon a time, an a beautiful put the coolful was not adventured. He had saw a nor yanger again. Timmy smiled and the bugg greathen. [END_OF_STORY]"*
- **Prompt:** `"One day, a little girl named"` (Temp = 0.8, Top-$k$ = 40):
  > *"One day, a little girl named Lily. They said, "Lily, I would can it to get the gorl him." But Sran and Jack was so happy and says he stopped the cleace it his rund and said..."*

### Effect of Sampling Temperature ($T$):
- **$T = 0.2$ (Greedy / Conservative):** Highly repetitive, safe local word choices:
  > *"Once upon a time, there was a big big started to the box and said, "I would so the could be careful the bird and said..."*
- **$T = 0.8$ (Optimal Balance):** Coherent phrase structures, dialog markers, and character names.
- **$T = 1.4$ (High Entropy):** Lexical distortion and punctuation anomalies:
  > *"From his cam, put then, off Sacks immy! She rew abin him. But Lilr yes, ever someticing Branwaly, the bugg greStien's..."*

### Ablation Study Summary (`experiments.csv`):
| Experiment | Layers | Heads | Epochs | Parameters | Val Loss | Val Perplexity | Duration (s) |
|---|---|---|---|---|---|---|---|
| **Layers: 1** | 1 | 4 | 4 | 223,744 | 2.0138 | 7.492 | 5.0 |
| **Layers: 2** | 2 | 4 | 4 | 422,016 | 1.9901 | 7.316 | 8.5 |
| **Baseline (4L, 4H)** | 4 | 4 | 4 | 818,560 | 1.9506 | 7.033 | 16.0 |
| **Heads: 1** | 4 | 1 | 4 | 818,560 | 1.9396 | 6.956 | 12.5 |
| **Heads: 8** | 4 | 8 | 4 | 818,560 | 1.9529 | 7.049 | 20.2 |
| **Epochs: 2** | 4 | 4 | 2 | 818,560 | 2.2395 | 9.388 | 7.9 |
| **Epochs: 8** | 4 | 4 | 8 | 818,560 | 1.4796 | 4.391 | 32.0 |

---

## 5. Critical Observations & Analysis

1. **Training Loss vs. Validation Loss Dynamics:**
   Across all 10 epochs, validation loss consistently measured lower than training loss. This occurs because training loss is calculated as an average across steps under active dropout ($p=0.1$), whereas validation loss is evaluated deterministically in evaluation mode with dropout disabled, eliminating random feature masking.
2. **Impact of Training Duration vs. Depth:**
   Increasing the training budget from 2 to 8 epochs yielded a massive perplexity reduction of **4.997 points** ($9.388 \rightarrow 4.391$). Conversely, increasing layer depth from 1 to 4 layers at fixed 4 epochs produced a modest perplexity gain of **0.459 points** ($7.492 \rightarrow 7.033$) while nearly quadrupling parameter count and wall-clock time. This demonstrates that optimization steps and sample exposure dominate sheer parameter scaling in sub-million parameter models.
3. **Head Allocation Trade-off:**
   Allocating 1 head yielded a slightly lower validation perplexity ($6.956$) compared to 8 heads ($7.049$). With an embedding dimension of $d_{\text{model}} = 128$, an 8-head configuration reduces the subspace dimension per head to $d_k = 16$, which constrains the expressiveness of projected key-query relationships.
4. **Character-Level Representation Bottleneck:**
   Character tokenization eliminates Out-Of-Vocabulary (OOV) tokens and retains a compact vocabulary ($V=69$), but inflates sequence lengths. A 128-token window spans only $\approx 25$ English words, limiting the model's ability to maintain long-range thematic coherence.

---

## 6. Mechanisms Used to Improve Performance

- **Self-Attention & Multi-Head Processing:** Enables tokens to dynamically attend to prior sequence context; multiple heads project into distinct representational subspaces.
- **Causal Masking:** Enforces strict lower-triangular attention masks ($-\infty$ in upper triangle) to ensure training mirrors autoregressive inference.
- **Learnable Positional Embeddings:** Injects spatial position awareness into permutation-invariant attention matrices.
- **Residual Connections & Pre-LN:** Stabilizes backpropagation across deep layers by maintaining unobstructed gradient highways.
- **Weight Tying:** Shares weights between input token embeddings and output linear classification heads, reducing parameter memory by $V \times d_{\text{model}}$ and mitigating representation divergence.
- **Optimization Strategy:** AdamW with weight decay ($0.01$), linear warmup (10% of total steps), cosine learning rate decay, and gradient clipping (norm 1.0) prevent gradient explosion and optimize parameter convergence.
- **Decoding Controls:** Temperature scaling and Top-$k$ truncation effectively balance generative diversity against syntactic degeneration.

---

## 7. Learning Outcomes Achieved
- Formulated and verified a decoder-only generative Transformer architecture from scratch in PyTorch.
- Acquired practical mastery over causal masking, scaled dot-product attention, and autoregressive sliding window batching.
- Gained rigorous competency in loss curve analysis, perplexity evaluation, and hyperparameter sensitivity studies.
- Deployed a web-accessible generative demo utilizing Gradio.
