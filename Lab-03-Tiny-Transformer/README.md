# Lab 03: Developing a Tiny Transformer Language Model

**Module:** PUSL3205 – Large Language Models and Generative AI  
**Student:** M G S Herath  

## Objective
Implement a small decoder-only Transformer language model from scratch in PyTorch, train it for next-token prediction on a story dataset, evaluate loss and perplexity, experiment with model/generation settings, and examine core Transformer mechanisms[cite: 2, 69].

## Tasks and Implementation
- **Dataset & Preprocessing:** Loaded stories from `roneneldan/TinyStories` (with a local fallback list if offline), inspected text/word lengths, created a character-level vocabulary with an end-of-sequence token (`<EOS>`), and built shifted input/target sequences for next-token prediction[cite: 2, 69].
- **Transformer Architecture:** Defined token embeddings, positional embeddings, causal masked multi-head self-attention, pre-layer normalization (`LayerNorm`), `GELU` feed-forward layers, residual connections, and weight tying between token embeddings and the output projection[cite: 2, 69].
- **Training, Evaluation & Experiments:** Trained with `AdamW`, cross-entropy loss, and gradient clipping; tracked training/validation loss and perplexity ($\exp(\text{loss})$); generated text from prompts across temperatures; tested variations in layers/heads/epochs; and saved weights and configuration[cite: 2, 69].

## Results and Evidence
- **Gradio Story Output:** Saved at `Lab-03-Tiny-Transformer/results/gradio_story_output.png`[cite: 2, 61, 68].
- **Notebook:** Saved at `Lab-03-Tiny-Transformer/notebooks/Lab_03_Tiny_Transformer.ipynb`.

## Observations
- Small character-level models pick up spelling, spacing, and punctuation patterns before producing coherent multi-sentence plots over short context windows.
- Lower temperatures keep output safer and more repetitive, while higher temperatures increase variation along with more spelling errors.

## Learning Outcomes
- Understood how causal masking prevents attending to future tokens during autoregressive generation[cite: 2, 69].
- Learned how attention, feed-forward blocks, residual connections, layer normalization, and saved checkpoints work together in a decoder Transformer[cite: 2, 69].
