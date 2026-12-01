# Lab 04: Fine-Tuning an LLM using LoRA
**Module:** PUSL3205 - Large Language Models and Generative AI  
**Notebook:** `notebooks/Lab_Sheet_4_Fine_Tuning.ipynb` (Executed on CPU)

## Objective
Fine-tune Qwen/Qwen2.5-0.5B-Instruct on a 35-pair Q&A dataset for Apex Computers (Kandy) using LoRA with Hugging Face PEFT and TRL, and compare the original and fine-tuned models on unseen test questions.

## Hardware & GPU Check
- **GPU Available:** No (`torch.cuda.is_available()` returned `False`), so training ran on CPU in `float32` using plain LoRA rather than 4-bit QLoRA.
- **Why a GPU is useful:** LLM fine-tuning relies heavily on parallel matrix multiplications and VRAM for weights, gradients, and optimizer states, making GPUs much faster than CPUs.

## Training & Results
- **Model:** `Qwen/Qwen2.5-0.5B-Instruct`
- **LoRA Config:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05` (~1.75% trainable parameters)
- **Epochs / Steps:** 4 epochs (36 steps), batch size 4, learning rate `2e-4`
- **Loss:** 4.7941 (start) to 0.5337 (end) over 982.2s (~16.37 min)
- **Evaluation:** Tested 13 unseen questions across Rephrased, New combination, Not in training (hallucination check), and General knowledge groups.

## Key Observations
- Fine-tuning shifted style and LKR currency formatting toward the shop context, but limited epochs meant not all facts/numbers were memorized.
- Both models still hallucinated on unmentioned items (e.g., PS5, Core Ultra 9), showing why RAG or refusal training helps.
- General knowledge was retained.
