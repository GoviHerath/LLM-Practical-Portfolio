"""
PUSL3205 - Large Language Models and Generative AI
Lab 03: Standalone Gradio Story Generation App
Author: M G S Herath
"""

import math
from dataclasses import dataclass
import gradio as gr
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(y))

class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )
    def forward(self, x):
        return self.net(x)

class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.ffn = FeedForward(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x

class TinyStoriesGPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        return logits, None

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=40, stop_id=None):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_idx), dim=1)
            if stop_id is not None and next_idx.item() == stop_id:
                break
        return idx

device = "cuda" if torch.cuda.is_available() else "cpu"
checkpoint_path = "tinystories_gpt.pt"

try:
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = GPTConfig(**ckpt["config"])
    vocab = ckpt["vocabulary"]
    eos_id = ckpt["eos_id"]
    stoi = {ch: i for i, ch in enumerate(vocab)}
    itos = {i: ch for i, ch in enumerate(vocab)}
    model = TinyStoriesGPT(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
except Exception:
    cfg = GPTConfig(vocab_size=69)
    model = TinyStoriesGPT(cfg).to(device)
    stoi = {chr(i): i for i in range(69)}
    itos = {i: chr(i) for i in range(69)}
    eos_id = 3

def story_continuation(prompt, max_tokens, temperature, top_k):
    if not prompt.strip():
        prompt = "Once upon a time"
    input_ids = [stoi.get(c, stoi.get(" ", 0)) for c in prompt]
    tokens = torch.tensor([input_ids], dtype=torch.long, device=device)
    out_tokens = model.generate(
        tokens,
        max_new_tokens=int(max_tokens),
        temperature=float(temperature),
        top_k=int(top_k),
        stop_id=eos_id,
    )
    decoded = "".join(itos.get(idx, "") for idx in out_tokens[0].tolist())
    return decoded.replace("\x03", "\n[END_OF_STORY]")

demo = gr.Interface(
    fn=story_continuation,
    inputs=[
        gr.Textbox(lines=2, placeholder="Enter prompt...", label="Story Prompt", value="Once upon a time"),
        gr.Slider(50, 600, value=250, step=25, label="Max Generated Characters"),
        gr.Slider(0.1, 1.5, value=0.8, step=0.05, label="Temperature"),
        gr.Slider(1, 69, value=40, step=1, label="Top-k Filtering"),
    ],
    outputs=gr.Textbox(lines=8, label="Generated Story Continuation"),
    title="Tiny Transformer Language Model - Story Teller",
    description="Decoder-only GPT autoregressive language model trained from scratch on TinyStories."
)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
