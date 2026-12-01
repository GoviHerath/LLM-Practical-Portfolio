# Lab 04: Fine-Tuning an LLM using LoRA
**Module:** PUSL3205 – Large Language Models and Generative AI  
**Notebook:** [Lab_Sheet_4_Fine_Tuning.ipynb](./notebooks/Lab_Sheet_4_Fine_Tuning.ipynb) (Executed on CPU in Colab)

---

## Laboratory Session
**Lab 04 – Fine-Tuning an LLM using LoRA / QLoRA**

## Objective
Fine-tune a small instruction-tuned causal language model (`Qwen/Qwen2.5-0.5B-Instruct`) on a domain-specific question-and-answer dataset using parameter-efficient fine-tuning (LoRA) with Hugging Face `PEFT` and `TRL`, and compare the original and fine-tuned models on the same test questions, including questions that were not present in the training dataset.

---

## Repository Files & Evidence Links
- **Notebook:** [notebooks/Lab_Sheet_4_Fine_Tuning.ipynb](./notebooks/Lab_Sheet_4_Fine_Tuning.ipynb)
- **Adapter Config & Tokenizer:** [apex_lora_adapter](./apex_lora_adapter) ([adapter_config.json](./apex_lora_adapter/adapter_config.json), [tokenizer_config.json](./apex_lora_adapter/tokenizer_config.json), [chat_template.jinja](./apex_lora_adapter/chat_template.jinja), [Adapter README](./apex_lora_adapter/README.md))
- **Results Data:** [gpu_info.json](./results/gpu_info.json), [training_dataset.json](./results/training_dataset.json), [metrics.json](./results/metrics.json), [comparison.csv](./results/comparison.csv), [comparison.md](./results/comparison.md), [score_summary.csv](./results/score_summary.csv)
- **Result Charts:** [training_loss.png](./results/training_loss.png), [score_comparison.png](./results/score_comparison.png)
- **Screenshots:** [gpu-check.png](./screenshots/gpu-check.png), [dataset.png](./screenshots/dataset.png), [training-log.png](./screenshots/training-log.png), [training2-log.jpg](./screenshots/training2-log.jpg), [trainingg.jpg](./screenshots/trainingg.jpg), [comparison.png](./screenshots/comparison.png)

---

## Tasks and Implementation

1. **Install Required Libraries:**  
   Installed `transformers`, `datasets`, `peft`, `trl`, `accelerate`, and `bitsandbytes`.

2. **Check GPU Availability:**  
   - **What GPU is available?** No GPU was available (`torch.cuda.is_available()` returned `False`), so fine-tuning ran on the CPU ([results/gpu_info.json](./results/gpu_info.json)). Because 4-bit QLoRA with `bitsandbytes` requires a compatible NVIDIA GPU, plain LoRA was used instead.  
   - **Why is a GPU useful for LLM fine-tuning?** Fine-tuning relies heavily on large matrix multiplications, which GPUs execute in parallel across many cores much faster than a CPU. GPU memory (VRAM) also holds model weights, activations, gradients, and optimizer states, which determines feasible model and batch sizes and makes 4-bit QLoRA valuable when VRAM is limited.

3. **Choose Model:**  
   Selected `Qwen/Qwen2.5-0.5B-Instruct` (~494M base parameters), an instruction-tuned causal language model with chat template support and compatibility with current Hugging Face tools.

4. **Create Domain Dataset:**  
   Created **35 question-and-answer pairs** about a fictional computer shop, **Apex Computers** in Kandy (opening hours, contact details, laptop/component/peripheral pricing in LKR, warranty terms, delivery, payment/instalments, and repair/IT services), saved in [results/training_dataset.json](./results/training_dataset.json) and formatted as chat `messages` (`system`, `user`, `assistant`).

5. **Configure LoRA (`PEFT`):**  
   Configured `LoraConfig` with `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `bias="none"`, `task_type="CAUSAL_LM"`, and target modules `["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`, resulting in 8,798,208 trainable parameters out of 502,830,976 total parameters (~1.75%).

6. **Supervised Fine-Tuning (`TRL` `SFTTrainer`):**  
   Trained with `SFTTrainer` / `SFTConfig` for **4 epochs (36 steps)**, batch size `4`, learning rate `2e-4`, cosine learning rate scheduler, and max sequence length `256` on CPU.

7. **Test Original vs. Fine-Tuned Model & Reload Adapter:**  
   Evaluated both models with greedy decoding on **13 unseen test questions** (none in the training set) across four groups: **A. Rephrased** (6 questions), **B. New combination** (3 questions), **C. Not in training** (2 hallucination-check questions), and **D. General knowledge** (2 questions). Saved the LoRA adapter and tested reloading it with `PeftModel.from_pretrained`.

---

## Results and Evidence

- **Device / Mode:** CPU (`CUDA: False`), plain LoRA
- **Trainable Parameters:** 8,798,208 of 502,830,976 (~1.75%)
- **Training Epochs / Steps:** 4 epochs / 36 steps (batch size 4, learning rate `2e-4`)
- **Training Time:** 982.2 seconds (~16.37 minutes)
- **Training Loss:** Started at `4.7941` (Step 1) and ended at `0.5337` (Step 36) ([results/training_loss.png](./results/training_loss.png), [screenshots/training-log.png](./screenshots/training-log.png))
- **Saved Adapter Size:** ~46.8 MB ([apex_lora_adapter](./apex_lora_adapter))

### Score Summary (Keyword Check)

| Group | Original Correct | Fine-Tuned Correct | Questions |
| :--- | :---: | :---: | :---: |
| **A. Rephrased** | 2 | 2 | 6 |
| **B. New combination** | 1 | 1 | 3 |
| **D. General knowledge** | 2 | 2 | 2 |
| **Total** | **5** | **5** | **11** |

*(Group C—not in training data—is inspected qualitatively rather than by keyword score; full outputs are in [results/comparison.csv](./results/comparison.csv) and [results/comparison.md](./results/comparison.md), and plots in [results/score_comparison.png](./results/score_comparison.png) and [screenshots/comparison.png](./screenshots/comparison.png).)*

---

## Observations

- **Style vs. Factual Accuracy:** Fine-tuning shifted responses toward the Apex Computers context and LKR currency, while keyword scores remained tied at `5/11` across the 11 keyword-scored questions, showing that a small synthetic dataset and 4 epochs on CPU are not enough to reliably lock in every specific fact or figure.
- **Hallucinations on Unseen Items (Group C):** Both models answered questions outside the training data (such as PlayStation 5 stock and Intel Core Ultra 9 pricing) without abstaining, showing that fine-tuning on positive Q&A pairs alone does not teach a model to say it does not know; refusal examples or RAG are needed for grounded, up-to-date facts.
- **General Knowledge Retained (Group D):** Both models answered general questions (such as GPU and thermal paste) accurately, indicating that lightweight LoRA adaptation did not erase general knowledge.
- **Limitations:** Small synthetic dataset (35 pairs), no separate validation split, greedy decoding, CPU execution time (~16.37 minutes), and simple keyword matching.

---

## Learning Outcomes
- Learned how to set up and run LoRA fine-tuning with Hugging Face `transformers`, `datasets`, `peft`, `trl`, and `accelerate`.
- Understood why GPUs accelerate matrix multiplications and VRAM matters for LLM training and QLoRA.
- Learned how to structure chat fine-tuning data, evaluate before and after fine-tuning on unseen questions (including hallucination and general-knowledge checks), and save/reload LoRA adapters.
