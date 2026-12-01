# Lab 03: Developing a Tiny Transformer Language Model

**Module:** PUSL3205 – Large Language Models and Generative AI  
**Coursework Element:** P1 Practical Portfolio (20%)  
**Student Name:** M G S Herath  
**Notebook:** [notebooks/Lab_Sheet_3_Tiny_Transformer.ipynb](notebooks/Lab_Sheet_3_Tiny_Transformer.ipynb)  
**Standalone App:** [chat_app.py](chat_app.py)  
**Execution Environment:** Google Colab (NVIDIA T4 GPU, Python 3, Random Seed = `707`)

---

## 1. Objective
Build a compact decoder-only (GPT-style) autoregressive Transformer language model from scratch in PyTorch, train it on a subset of the `roneneldan/TinyStories` dataset for character-level next-token prediction, evaluate training and validation loss along with perplexity and bits-per-character, generate stories across prompts and sampling temperatures, run controlled experiments varying layers, attention heads, and training epochs, and serve story continuations interactively via Gradio.

---

## 2. Tasks and Implementation Details

| # | Task | What Was Done in the Notebook |
| :--- | :--- | :--- |
| **1** | **Load the Dataset** | Streamed `roneneldan/TinyStories` from Hugging Face Hub (`1,500` training stories and `250` validation stories, with a safe fallback corpus if offline), printed sample stories, and plotted character and word length distributions ([results/dataset_lengths.png](results/dataset_lengths.png)). |
| **2** | **Preprocess the Text** | Built a character-level vocabulary from the training stories (`68` tokens, replacing rare characters `< 10` occurrences with a space) plus a custom end-of-story delimiter (`\x03`). |
| **3** | **Prepare Training Data** | Sampled random context windows of `128` characters (`batch_size = 64`) where target sequences are shifted by one character position for next-character prediction. |
| **4** | **Build Transformer Architecture** | Implemented token embeddings (`wte`), positional embeddings (`wpe`), causal masked multi-head self-attention (`CausalSelfAttention`), feed-forward blocks (`FeedForward` with `GELU`), residual connections, pre-layer normalization (`LayerNorm`), and tied embedding / LM head weights (`GPT`). |
| **5** | **Initialize the Model** | Configured the main model (`n_layer = 4`, `n_head = 4`, `n_embd = 128`, `block_size = 128`, `dropout = 0.1`, `818,432` parameters), initialized weights with `0.02` std (and residual scaling `0.02 / sqrt(2 * n_layer)`), and set up `AdamW` (`lr = 1e-3`, `betas = (0.9, 0.99)`, `weight_decay = 0.01`) with cross-entropy loss. |
| **6** | **Train the Model** | Trained the main model for `6` epochs x `100` steps (`600` steps total) using a linear learning-rate warmup and cosine decay schedule, gradient clipping (`1.0`), and `batch_size = 64` on T4 GPU (`seed = 707`). |
| **7** | **Monitor Training** | Recorded training and validation loss after every epoch and saved the loss curve plot to [results/loss_curves.png](results/loss_curves.png). |
| **8** | **Evaluate the Model** | Evaluated training and validation loss, validation perplexity (`exp(val_loss)`), bits per character (`val_loss / ln(2)`), and random-guess perplexity (`68`), saving metrics to [results/metrics.json](results/metrics.json). |
| **9** | **Generate Stories** | Generated continuations from three starting prompts (`"Once upon a time"`, `"One day, a little girl named"`, `"The dog was very"`) at temperature `0.8` (`top_k = 40`), compared temperatures `0.3`, `0.8`, and `1.3` (`top_k = None`), and saved outputs to [results/generated_samples.txt](results/generated_samples.txt). |
| **10** | **Experiment with Model Settings** | Ran `7` controlled experiments (`60` steps per epoch; `3` epochs for layer/head runs, `2` and `6` epochs for epoch runs) across `1`, `2`, and `4` layers, `1`, `4`, and `8` heads, and `2` and `6` epochs; saved [results/experiments.csv](results/experiments.csv), [results/experiment_val_loss.png](results/experiment_val_loss.png), [results/experiment_perplexity.png](results/experiment_perplexity.png), and [results/experiment_samples.txt](results/experiment_samples.txt). |
| **11** | **Save Model** | Saved model weights, config, vocabulary (`chars`), and `eos_id` to `tinystories_gpt.pt` (`3.6 MB`) plus `model_config.json`, reloaded the checkpoint, and verified identical outputs (`True`). |
| **Optional** | **Chat Window with Gradio** | Built a Gradio chat interface (`gr.ChatInterface`) with sliders for max new characters, temperature, and top-k, capturing interactive story output in [results/gradio_story_output.png](results/gradio_story_output.png). |

---

## 3. Settings Used (My Run)

| Setting | Value Used |
| :--- | :--- |
| **Device** | NVIDIA T4 GPU (`cuda`) |
| **Random Seed** | `707` |
| **Dataset Split** | `1,500` train stories (`1,302,454` tokens) / `250` validation stories (`223,350` tokens) |
| **Vocabulary Size** | `68` |
| **Main Model Config** | `4` layers, `4` heads, `128` embedding dim, `128` block size, `0.1` dropout (`818,432` parameters) |
| **Main Model Training** | `6` epochs x `100` steps (`600` steps), batch size `64`, finished in `0.34` minutes (`~21s`) |
| **Experiments** | `60` steps per epoch; `3` epochs for layer/head runs; `2` and `6` epochs for epoch runs |

---

## 4. Results and Evidence

### Dataset Summary (`1,500` Training Stories, `1,300,954` Total Story Characters)

| Statistic | Characters | Words | Paragraphs | Sentences (approx) |
| :--- | :--- | :--- | :--- | :--- |
| **count** | `1500.0` | `1500.0` | `1500.0` | `1500.0` |
| **mean** | `867.3` | `169.5` | `9.1` | `18.5` |
| **std** | `371.2` | `74.7` | `6.5` | `13.2` |
| **min** | `274.0` | `61.0` | `1.0` | `5.0` |
| **25%** | `661.0` | `129.0` | `5.0` | `12.0` |
| **50%** | `775.5` | `150.0` | `7.0` | `14.0` |
| **75%** | `935.0` | `180.0` | `11.0` | `17.0` |
| **max** | `4123.0` | `837.0` | `77.0` | `122.0` |

![Story Length Distributions](results/dataset_lengths.png)

### Training Progression (`6` Epochs)

| Epoch | Train Loss | Val Loss | Val Perplexity | Elapsed |
| :--- | :--- | :--- | :--- | :--- |
| **1/6** | `2.7865` | `2.3094` | `10.07` | `4s` |
| **2/6** | `2.2793` | `2.1585` | `8.66` | `7s` |
| **3/6** | `2.1243` | `1.9266` | `6.87` | `10s` |
| **4/6** | `1.9735` | `1.7716` | `5.88` | `14s` |
| **5/6** | `1.8709` | `1.6764` | `5.35` | `17s` |
| **6/6** | `1.8126` | `1.6354` | `5.13` | `21s` |

![Training and Validation Loss Curves](results/loss_curves.png)

### Final Metrics (Main Model, [results/metrics.json](results/metrics.json))

| Metric | Value |
| :--- | :--- |
| **Parameters** | `818,432` |
| **Initial Loss (untrained)** | `4.217` (random guessing = `ln(68)` = `4.220`) |
| **Train Loss** | `1.6659` |
| **Val Loss** | `1.6342` |
| **Val Perplexity** | `5.126` |
| **Val Bits Per Character** | `2.358` |
| **Random-Guess Perplexity (= vocabulary size)** | `68` |
| **Training Time** | `0.34` minutes (`0.3` min reported at end of main training loop) |

### Generated Stories ([results/generated_samples.txt](results/generated_samples.txt))
- **Prompt `"Once upon a time"`, temperature `0.8`, top-k `40`:**
  > `Once upon a time, it herpe alllay saxpl and the little would for rame. She ady ared to snodet the row at be agend. He say bent the auppe bing whicht thimeng to the was in a pay. Once the downther. He so hand bet that whis moy and to was the id was sheating munt she askid. The was ther the erand heres and gord and d`
- **Prompt `"One day, a little girl named"`, temperature `0.8`, top-k `40`:**
  > `One day, a little girl named and herped and her the said. One theme day, lotar her tatte beared. They decared run at be aged the they bent the auppe bing whicht thimeng to the was in a pay. Once the downther. The bigsty and that whis moy and to was the id was sheating munt she askid. The was ther the erand heres and gord and d`
- **Prompt `"The dog was very"`, temperature `0.8`, top-k `40`:**
  > `The dog was very and herped and her bil haved was to minge Lily arand lok to beared. They decared a the ver aged the they ber ouckee! He with with to kiten it the boy, was he malp. They a ling out had bigsty and thatim them day dhe was so seed illl boay camed it wOnte the so fameamy. He was a his allly and and shid`

#### Effect of Temperature on `"Once upon a time"` (`top_k = None`)
| Temperature | Observed Behaviour |
| :--- | :--- |
| **`0.3`** | Repetitive short words and phrases (`"the gor the bat car and he big and to the bard to the can play..."`). |
| **`0.8`** | Moderate variety with partial/invented words (`"Once upon a timen the liok a the crothe some bith hon groming..."`). |
| **`1.3`** | High variety with many garbled words, unusual characters, and stray punctuation (`"Thabow thent.cheot Slived..."`). |

### Experiments ([results/experiments.csv](results/experiments.csv))

| Experiment | Layers | Heads | Epochs | Parameters | Val Loss | Val Perplexity | Time (s) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Layers: 1** | `1` | `4` | `3` | `223,616` | `2.2814` | `9.790` | `2` |
| **Layers: 2** | `2` | `4` | `3` | `421,888` | `2.2729` | `9.707` | `4` |
| **Baseline (4 layers, 4 heads)** | `4` | `4` | `3` | `818,432` | `2.2492` | `9.481` | `7` |
| **Heads: 1** | `4` | `1` | `3` | `818,432` | `2.2621` | `9.604` | `5` |
| **Heads: 8** | `4` | `8` | `3` | `818,432` | `2.2451` | `9.441` | `8` |
| **Epochs: 2** | `4` | `4` | `2` | `818,432` | `2.3178` | `10.154` | `4` |
| **Epochs: 6** | `4` | `4` | `6` | `818,432` | `2.0039` | `7.418` | `13` |

![Validation Loss per Experiment](results/experiment_val_loss.png)
![Final Perplexity per Experiment](results/experiment_perplexity.png)

Additional per-experiment story samples are saved in [results/experiment_samples.txt](results/experiment_samples.txt).

### Gradio Chat Window ([results/gradio_story_output.png](results/gradio_story_output.png))
Interactive story continuation UI launched via Gradio in the notebook.

![Gradio Story Output](results/gradio_story_output.png)

---

## 5. Observations
- **Training and loss:** Starting from an initial loss of `4.217` (close to the uniform `68`-character baseline `ln(68) = 4.220`), the main model's validation loss improved to `1.6342` (`val_perplexity = 5.126`, `val_bits_per_char = 2.358`) across `6` epochs (`600` steps). Validation loss stayed below training loss (`1.6354` vs `1.8126` at epoch 6) because training loss averages steps while dropout is active, whereas validation loss evaluates deterministically with dropout off.
- **Generated text:** With `1,500` stories and `6` epochs on a character-level model (`818,432` parameters, `128`-character context), the model picks up basic word/sentence rhythm, spacing, and common names/openings like `"Lily"` or `"Once upon a time"`, but still produces many invented or garbled words and lacks coherent long-form plot. Lower temperature (`0.3`) increases repetition, while higher temperature (`1.3`) increases word distortion.
- **Experiments (`60` steps/epoch):** Increasing epochs from `2` to `6` gave the largest improvement in this ablation set, lowering validation loss from `2.3178` to `2.0039` (perplexity `10.154` down to `7.418`). Changing layers (`1` -> `2` -> `4`) shifted validation loss modestly (`2.2814` -> `2.2729` -> `2.2492`), and changing heads (`1`, `4`, `8`) produced close validation losses (`2.2621`, `2.2492`, `2.2451`) with identical parameter counts (`818,432`). Because experiments used `60` steps per epoch (and `2-6` epochs), their losses/perplexities are higher than the `600`-step main model and should be compared within the experiment set.

---

## 6. Learning Outcomes
- Built a decoder-only character-level Transformer from scratch in PyTorch with token/positional embeddings, causal self-attention, `GELU` feed-forward layers, pre-layer normalization, residual connections, and tied weights.
- Constructed shifted input-target character windows (`block_size = 128`) for autoregressive next-token training and evaluated models using cross-entropy loss, bits per character, and perplexity.
- Observed how sampling temperature and `top_k` affect text repetition versus noise, and how training epochs versus layer/head counts affect validation perplexity in small runs.
- Saved, reloaded, and verified model checkpoints (`tinystories_gpt.pt` and `model_config.json`) and created a Gradio story continuation interface.

---

## 7. Mechanisms That Improve Performance
- **Causal self-attention & multi-head attention:** Lets each character attend to earlier characters in the `128`-char window across multiple attention subspaces.
- **Causal masking:** Prevents attending to future positions so training matches autoregressive generation.
- **Positional embeddings:** Adds token position information within the `128`-character context window.
- **Residual connections & pre-LayerNorm:** Stabilizes gradient flow across layers during training.
- **Weight tying:** Shares parameters between the token embedding table and `lm_head` to reduce parameter count.
- **Optimizer & schedule:** `AdamW` with weight decay, linear warmup + cosine decay, gradient clipping (`1.0`), and dropout (`0.1`) support stable optimization.
- **Temperature & top-k sampling:** Controls randomness and restricts sampling to the top `k` logits during generation.
