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



### Core Equations

1. **Scaled Dot-Product Attention with Causal Mask:**
   $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V$$
   Where $M_{ij} = 0$ for $i \ge j$, and $M_{ij} = -\infty$ for $i < j$, strictly preventing backward information leakage.

2. **Weight Tying:**
   The output linear classification weights are tied to the input embedding matrix ($W_{\text{lm\_head}} = W_{\text{token\_emb}}$), reducing overall parameter overhead while improving generalization on small vocabularies.

3. **Loss & Perplexity Formulation:**
   $$\mathcal{L}_{\text{CE}} = -\frac{1}{T}\sum_{t=1}^T \log P(x_t \mid x_{<t})$$
   $$\text{Perplexity} = \exp(\mathcal{L}_{\text{CE}}), \quad \text{BPC} = \frac{\mathcal{L}_{\text{CE}}}{\ln 2}$$

---

## 3. Tasks and Implementation Details

| Step | Task | Implementation Methodology |
| :--- | :--- | :--- |
| **1** | **Load the Dataset** | Streamed `roneneldan/TinyStories` from Hugging Face Hub (1,500 train, 250 validation stories). Computed corpus descriptive statistics and generated sequence length distributions. |
| **2** | **Preprocess the Text** | Implemented a character-level tokenizer with vocabulary size $V = 68$ (including custom `<EOS>` sentinel `\x03`), mapping rare characters to spaces. |
| **3** | **Preparing Training Data** | Built autoregressive sliding sequence batches ($B = 64, T = 128$) where target sequences are offset by $+1$ position ($y_t = x_{t+1}$). |
| **4** | **Transformer Architecture** | Constructed modular PyTorch classes: `CausalSelfAttention`, `FeedForward`, `TransformerBlock`, and `GPT` incorporating Pre-LN, GELU activations, and weight tying. |
| **5** | **Initialize the Model** | Initialized weights with $\mathcal{N}(0, 0.02)$ and residual projection scaling ($\sigma = \frac{0.02}{\sqrt{2 \cdot N_{\text{layer}}}}$). Configured AdamW optimizer ($\beta_1 = 0.9, \beta_2 = 0.99, \lambda = 0.01$). |
| **6** | **Train the Model** | Trained using cross-entropy loss, gradient clipping (norm 1.0), and a linear warmup-cosine decay schedule across 6 epochs. |
| **7** | **Monitor Training** | Logged epoch-level train/validation losses and generated convergence curves saved in `results/loss_curves.png`. |
| **8** | **Evaluate the Model** | Computed final validation loss, perplexity, and Bits Per Character (BPC), exported to `results/metrics.json`. |
| **9** | **Generate Stories** | Implemented multinomial sampling governed by temperature ($T \in [0.3, 1.3]$) and Top-$k$ truncation ($k = 40$). |
| **10** | **Model Settings Ablation** | Executed 7 controlled ablation runs exploring depth (1, 2, 4 layers), attention heads (1, 4, 8 heads), and epoch horizons (2, 6 epochs). |
| **11** | **Save Model & UI** | Serialized model checkpoint to `tinystories_gpt.pt` and deployed an interactive Gradio web application for real-time generation. |

---

## 4. Results and Empirical Evidence

### Corpus & Tokenizer Summary
* **Corpus Size:** 1,500 Training Stories | 250 Validation Stories
* **Character Count:** Mean = 867.3 chars | Min = 274.0 | Max = 4123.0
* **Word Count:** Mean = 169.5 words | Min = 61.0 | Max = 837.0
* **Total Token Stream:** 1,302,454 train tokens | 223,350 validation tokens
* **Vocabulary Size:** 68 unique tokens

### Baseline Model Training Performance
* **Total Trainable Parameters:** 818,432
* **Initial Loss:** 4.217 (Theoretical random guessing $\ln(68) \approx 4.220$)
* **Final Training Loss:** 1.6659
* **Final Validation Loss:** 1.6342
* **Final Validation Perplexity:** **5.126** (Significant drop from uniform baseline of 68.0)
* **Validation Bits Per Character (BPC):** 2.358
* **Total Training Duration:** 0.34 minutes (~21 seconds on NVIDIA T4 GPU)

### Epoch Progression

| Epoch | Train Loss | Val Loss | Val Perplexity | Step Time |
| :--- | :--- | :--- | :--- | :--- |
| 01 | 2.7865 | 2.3094 | 10.07 | 4s |
| 02 | 2.2793 | 2.1585 | 8.66 | 7s |
| 03 | 2.1243 | 1.9266 | 6.87 | 10s |
| 04 | 1.9735 | 1.7716 | 5.88 | 14s |
| 05 | 1.8709 | 1.6764 | 5.35 | 17s |
| 06 | 1.8126 | 1.6354 | 5.13 | 21s |

### Qualitative Model Generations
* **Prompt:** `"Once upon a time"` (Temp = 0.8, Top-$k$ = 40):
  > *"Once upon a time, it herpe alllay saxpl and the little would for rame. She ady ared to snodet the row at be agend. He say bent the auppe bing whicht thimeng to the was in a pay..."*

* **Prompt:** `"One day, a little girl named"` (Temp = 0.8, Top-$k$ = 40):
  > *"One day, a little girl named and herped and her the said. One theme day, lotar her tatte beared. They decared run at be aged the they bent the auppe bing whicht thimeng to the was in a pay..."*

### Effect of Sampling Temperature ($T$)
* **$T = 0.3$ (Greedy / Conservative):** Frequent local phrase repetition:
  > *"Once upon a time the gor the bat car and he big and to the bard to the can play. The at said, "That's said, "You mom and and the but to he was the so the pot..."*

* **$T = 0.8$ (Balanced Generation):** More lexical diversity, forming recognizable word units:
  > *"Once upon a timen the liok a the crothe some bith hon groming and the irdg pick. The amarde gre said, "We an was mom age ain he fieft the or his not card and..."*

* **$T = 1.3$ (High Entropy):** Lexical distortion and experimental phonetic combinations:
  > *"Once upon a timen they!\" Thabow thent.cheot Slived one the da“Cance 'shug pof cketh amgraneghe happy?\" He gzy. Lut ages it nomebufblt..."*

### Ablation Study Summary (`experiments.csv`)

| Experiment | Layers | Heads | Epochs | Parameters | Val Loss | Val Perplexity | Duration (s) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Layers: 1** | 1 | 4 | 3 | 223,616 | 2.2814 | 9.790 | 2 |
| **Layers: 2** | 2 | 4 | 3 | 421,888 | 2.2729 | 9.707 | 4 |
| **Baseline (4 layers, 4 heads)** | 4 | 4 | 3 | 818,432 | 2.2492 | 9.481 | 7 |
| **Heads: 1** | 4 | 1 | 3 | 818,432 | 2.2621 | 9.604 | 5 |
| **Heads: 8** | 4 | 8 | 3 | 818,432 | 2.2451 | 9.441 | 8 |
| **Epochs: 2** | 4 | 4 | 2 | 818,432 | 2.3178 | 10.154 | 4 |
| **Epochs: 6** | 4 | 4 | 6 | 818,432 | 2.0039 | 7.418 | 13 |

---

## 5. Critical Observations & Analysis

* **Training vs. Validation Convergence:** Across the 6 epochs, validation loss closely tracks training loss and drops steadily from 2.3094 to 1.6354 (Perplexity $10.07 \rightarrow 5.13$). Because evaluation is executed with dropout disabled, evaluation perplexity remains well-behaved without signs of catastrophic overfitting.
* **Impact of Training Duration vs. Depth:** Increasing training epochs from 2 to 6 epochs at fixed architecture produced a substantial perplexity drop of **2.736 points** ($10.154 \rightarrow 7.418$). Scaling layers from 1 to 4 at 3 epochs reduced perplexity by **0.309 points** ($9.790 \rightarrow 9.481$). This confirms that exposure to training iterations provides a higher immediate return than sheer parameter scaling at small data regimes.
* **Head Allocation Trade-off:** Varying attention heads between 1, 4, and 8 resulted in very tight perplexity margins ($9.604$, $9.481$, and $9.441$). At $d_{\text{model}} = 128$, head projections divide the space into 16, 32, or 128 dimensions, showing modest sensitivity to head count compared to optimization steps.
* **Character-Level Dynamics:** A character-level vocabulary of 68 tokens avoids unknown token artifacts and keeps projection matrices light, but demands longer sequence windows to capture complete contextual semantics.

---

## 6. Mechanisms Used to Improve Performance

* **Self-Attention & Multi-Head Processing:** Enables tokens to dynamically attend to prior sequence context; multiple heads project into distinct representational subspaces.
* **Causal Masking:** Enforces strict lower-triangular attention masks ($-\infty$ in upper triangle) to ensure training mirrors autoregressive inference.
* **Learnable Positional Embeddings:** Injects spatial position awareness into permutation-invariant attention matrices.
* **Residual Connections & Pre-LN:** Stabilizes backpropagation across deep layers by maintaining unobstructed gradient highways.
* **Weight Tying:** Shares weights between input token embeddings and output linear classification heads, reducing parameter memory by $V \times d_{\text{model}}$ and mitigating representation divergence.
* **Optimization Strategy:** AdamW with weight decay ($0.01$), linear warmup (10% of total steps), cosine learning rate decay, and gradient clipping (norm 1.0) prevent gradient explosion and optimize parameter convergence.
* **Decoding Controls:** Temperature scaling and Top-$k$ truncation effectively balance generative diversity against syntactic degeneration.

---

## 7. Learning Outcomes Achieved

* Formulated and verified a decoder-only generative Transformer architecture from scratch in PyTorch.
* Acquired practical mastery over causal masking, scaled dot-product attention, and autoregressive sliding window batching.
* Gained rigorous competency in loss curve analysis, perplexity evaluation, and hyperparameter sensitivity studies.
* Deployed a web-accessible generative demo utilizing Gradio.
