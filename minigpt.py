"""
minigpt.py — a small, complete, from-scratch GPT-style language model.

Everything a modern LLM does is here, just smaller: a tokenizer, an embedding
table, a stack of transformer blocks built out of causal self-attention and
MLPs, a next-token cross-entropy loss, an AdamW training loop, and sampling.
Nothing but PyTorch tensor primitives — no nn.Transformer, no HuggingFace.

Quickstart:
    python minigpt.py train --steps 2000        # train, saves minigpt.pt
    python minigpt.py sample --prompt "ROMEO:"  # generate from the checkpoint

See README_minigpt.md for a section-by-section explanation.
"""

from __future__ import annotations

import argparse
import math
import os
import time
import urllib.request
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
from torch.nn import functional as F


# ---------------------------------------------------------------------------
# SECTION 1 — Configuration
# ---------------------------------------------------------------------------
# Every architectural knob lives in one place so the model is fully described
# by a small struct. This is what gets saved into the checkpoint, so loading
# never has to guess the shape of the weights it is about to restore.

@dataclass
class GPTConfig:
    vocab_size: int = 0      # number of distinct tokens; filled in from the data
    block_size: int = 128    # context length: how many tokens the model can see
    n_layer: int = 4         # number of transformer blocks stacked in the trunk
    n_head: int = 4          # attention heads per block
    n_embd: int = 128        # width of the residual stream (must divide by n_head)
    dropout: float = 0.1     # regularization, active during training only


# ---------------------------------------------------------------------------
# SECTION 2 — Tokenizer
# ---------------------------------------------------------------------------
# A language model does not consume text, it consumes integers. The tokenizer
# is the (invertible) map between the two. Real LLMs use byte-pair encoding
# with ~50k-200k subword tokens; here every distinct character is its own
# token. That keeps the vocabulary tiny (~65 symbols) and the mapping trivial
# to read, at the cost of much longer sequences per unit of text.

class CharTokenizer:
    def __init__(self, text: str):
        # The vocabulary is the sorted set of characters that appear in the
        # corpus. Sorting makes it deterministic, so the same corpus always
        # yields the same integer ids and old checkpoints stay valid.
        self.chars = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, s: str) -> list[int]:
        # Unknown characters are skipped rather than crashing, so a prompt
        # containing a symbol the model never saw still runs.
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[int(i)] for i in ids)


# ---------------------------------------------------------------------------
# SECTION 3 — Data loading and batching
# ---------------------------------------------------------------------------
# Training data is one long stream of token ids. A batch is just B random
# windows of length block_size cut out of that stream, paired with the same
# windows shifted one position to the left. That shift is the entire learning
# signal: at every position the target is literally the next token.

DATA_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/"
    "master/data/tinyshakespeare/input.txt"
)

FALLBACK_TEXT = (
    "the quick brown fox jumps over the lazy dog\n"
    "pack my box with five dozen liquor jugs\n"
) * 200


def load_text(path: str = "input.txt") -> str:
    """Read the corpus, downloading a small public-domain one on first run."""
    if not os.path.exists(path):
        try:
            print(f"downloading corpus -> {path}")
            urllib.request.urlretrieve(DATA_URL, path)
        except Exception as e:  # offline: fall back to a toy corpus
            print(f"download failed ({e}); using built-in fallback text")
            return FALLBACK_TEXT
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def make_splits(data: torch.Tensor, val_frac: float = 0.1):
    """Hold out the tail of the stream so we can measure real generalization.

    The split is contiguous, not random: with a sliding-window sampler,
    randomly interleaved train/val positions would share overlapping context
    and the validation loss would be optimistically biased.
    """
    n = int(len(data) * (1 - val_frac))
    return data[:n], data[n:]


def get_batch(split_data: torch.Tensor, cfg: GPTConfig, batch_size: int, device: str):
    """Sample one (inputs, targets) batch of shape (batch_size, block_size)."""
    # Pick B random start offsets. -1 leaves room for the shifted target.
    ix = torch.randint(len(split_data) - cfg.block_size - 1, (batch_size,))
    x = torch.stack([split_data[i : i + cfg.block_size] for i in ix])
    y = torch.stack([split_data[i + 1 : i + 1 + cfg.block_size] for i in ix])
    return x.to(device), y.to(device)


# ---------------------------------------------------------------------------
# SECTION 4 — Causal self-attention
# ---------------------------------------------------------------------------
# This is the one mechanism that makes a transformer a transformer: it lets
# every position look at earlier positions and pull in whatever it needs.
#
# Each token emits three vectors: a query ("what am I looking for?"), a key
# ("what do I offer?") and a value ("what do I hand over if chosen?"). The
# score between positions i and j is q_i · k_j; softmax over j turns those
# scores into weights; the output at i is the weighted sum of values. Because
# each of the n_head heads does this in its own subspace, one head can track
# subject-verb agreement while another tracks quotation marks.
#
# "Causal" means position i may only attend to positions <= i. Without that
# mask the model could read the answer off the future and the training signal
# would be worthless.

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head

        # One fused projection produces q, k and v for every head at once —
        # mathematically identical to three separate Linears, but a single
        # bigger matmul, which is meaningfully faster.
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        # Mixes the heads' outputs back into the residual stream.
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

        self.attn_dropout_p = cfg.dropout
        self.resid_dropout = nn.Dropout(cfg.dropout)

        # A lower-triangular matrix of ones: mask[i, j] == 1 iff j <= i.
        # Registered as a buffer so it moves with .to(device) and is saved
        # alongside the weights, but is not a trainable parameter.
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(cfg.block_size, cfg.block_size)).view(
                1, 1, cfg.block_size, cfg.block_size
            ),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape  # batch, time (tokens), channels (n_embd)

        # Project once, then split into q, k, v of shape (B, T, C) each.
        q, k, v = self.qkv(x).split(C, dim=2)

        # Reshape each into (B, n_head, T, head_dim) so the heads become a
        # batch dimension and all of them are computed in parallel.
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # scores[b, h, i, j] = how much token i wants to read from token j.
        # Dividing by sqrt(head_dim) keeps the variance of the dot product
        # near 1; without it, wide heads produce huge logits and softmax
        # saturates into a one-hot, killing the gradient.
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Causal masking: set every future position to -inf so that after
        # softmax it receives exactly zero weight.
        scores = scores.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))

        att = F.softmax(scores, dim=-1)
        att = F.dropout(att, p=self.attn_dropout_p, training=self.training)

        out = att @ v                                  # (B, n_head, T, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # re-merge heads
        return self.resid_dropout(self.proj(out))


# ---------------------------------------------------------------------------
# SECTION 5 — Position-wise feed-forward network
# ---------------------------------------------------------------------------
# Attention moves information *between* positions; it is a weighted average,
# so on its own it cannot compute much. The MLP is where per-token computation
# happens: it runs independently on each position, expanding to 4x width,
# applying a nonlinearity, and projecting back. Roughly two thirds of a
# transformer's parameters live here, and it is where most factual knowledge
# is believed to be stored.

class FeedForward(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),                     # smooth ReLU variant used by GPT-2/3
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# SECTION 6 — Transformer block
# ---------------------------------------------------------------------------
# One block = communicate (attention), then think (MLP). Two design details
# carry most of the weight:
#
#   * Residual connections (x = x + f(x)). The block learns a *correction* to
#     the stream rather than replacing it, so gradients reach layer 0 through
#     the identity path even in a deep stack.
#   * Pre-normalization (norm inside the branch, not after the addition). This
#     leaves the residual path free of any normalization, which is what makes
#     deep transformers trainable without a learning-rate warmup babysitter.

class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = FeedForward(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


# ---------------------------------------------------------------------------
# SECTION 7 — The full model
# ---------------------------------------------------------------------------
# Token ids -> embeddings (+ position) -> N blocks -> final norm -> logits over
# the vocabulary. That is the whole of GPT; scale is the only thing separating
# this file from a frontier model.

class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg

        # Learned lookup table: id -> a vector of size n_embd.
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        # Attention is permutation-invariant — it sees a *set*, not a sequence.
        # A learned per-slot embedding is what tells the model about order.
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # Weight tying: the input embedding and the output projection are the
        # same matrix. Saves parameters and consistently improves loss, since
        # "the vector that means token t" and "the direction that predicts
        # token t" should agree.
        self.head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # GPT-2's scaled init: each block writes twice into the residual
        # stream, so shrink those two output projections by 1/sqrt(2*n_layer)
        # to keep the stream's variance from growing with depth.
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("net.2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        """idx: (B, T) token ids. Returns (logits, loss)."""
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sequence of {T} exceeds block_size"

        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))  # (B, T, n_embd)

        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.head(x)  # (B, T, vocab_size): one score per token, per position

        loss = None
        if targets is not None:
            # SECTION 7b — the loss.
            # Cross-entropy between the predicted distribution and the actual
            # next token, averaged over all B*T positions. Every position in
            # every sequence is a training example, which is why next-token
            # prediction is so sample-efficient. Flatten to (B*T, vocab) and
            # (B*T,) because F.cross_entropy expects 2D input.
            loss = F.cross_entropy(
                logits.view(B * T, -1), targets.reshape(B * T)
            )
        return logits, loss

    # -----------------------------------------------------------------------
    # SECTION 8 — Sampling / generation
    # -----------------------------------------------------------------------
    # Autoregressive decoding: predict a distribution for the next token,
    # sample one, append it, repeat. Note this is O(n^2) and recomputes the
    # whole prefix each step — real inference stacks a KV cache on top to
    # avoid that, which is an optimization, not a change in behaviour.
    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            # The model only has block_size position embeddings, so crop the
            # context to the most recent window.
            idx_cond = idx[:, -self.cfg.block_size :]
            logits, _ = self(idx_cond)

            # Only the last position predicts the next token; drop the rest.
            logits = logits[:, -1, :] / max(temperature, 1e-8)
            # temperature < 1 sharpens the distribution (safer, more repetitive);
            # temperature > 1 flattens it (more surprising, more incoherent).

            if top_k is not None:
                # Truncate to the k most likely tokens, so the long tail of
                # thousands of near-zero-probability tokens can never be
                # sampled by accident.
                k = min(top_k, logits.size(-1))
                thresh = torch.topk(logits, k, dim=-1).values[:, [-1]]
                logits = logits.masked_fill(logits < thresh, float("-inf"))

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


# ---------------------------------------------------------------------------
# SECTION 9 — Evaluation
# ---------------------------------------------------------------------------
# A single batch's training loss is noisy, and it is measured with dropout on.
# Averaging several batches in eval mode gives a number worth reading, and the
# train/val gap is the overfitting signal.

@torch.no_grad()
def estimate_loss(model, splits, cfg, batch_size, device, iters=50) -> dict:
    out = {}
    model.eval()
    for name, data in splits.items():
        losses = torch.zeros(iters)
        for i in range(iters):
            x, y = get_batch(data, cfg, batch_size, device)
            _, loss = model(x, y)
            losses[i] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


# ---------------------------------------------------------------------------
# SECTION 10 — Optimizer and learning-rate schedule
# ---------------------------------------------------------------------------
# Two standard practices that matter more than they look:
#
#   * Selective weight decay. Decay applies only to matrices (embeddings and
#     Linear weights). Biases and LayerNorm gains are 1-D and shrinking them
#     toward zero just fights the network's ability to scale activations.
#   * Warmup + cosine decay. A few hundred steps of linear ramp keeps early,
#     badly-scaled gradients from wrecking the initialization; the cosine tail
#     anneals the LR to near zero so the run settles instead of bouncing.

def configure_optimizer(model, lr: float, weight_decay: float = 0.1):
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    # betas=(0.9, 0.95) is the transformer convention: a shorter second-moment
    # memory than the (0.9, 0.999) default, which handles the sharp gradient
    # spikes of language modelling better.
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))


def lr_at(step: int, total: int, base_lr: float, warmup: int) -> float:
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.1 * base_lr + 0.9 * base_lr * 0.5 * (1 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# SECTION 11 — Training loop
# ---------------------------------------------------------------------------
# The five lines every deep-learning framework reduces to:
#   forward -> loss -> backward -> clip -> step.
# Everything else in this function is logging, scheduling, and checkpointing.

def train(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    text = load_text(args.data)
    tok = CharTokenizer(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    train_data, val_data = make_splits(data)
    splits = {"train": train_data, "val": val_data}

    cfg = GPTConfig(
        vocab_size=tok.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    model = GPT(cfg).to(device)
    opt = configure_optimizer(model, args.lr)

    print(
        f"device={device}  vocab={cfg.vocab_size}  tokens={len(data):,}  "
        f"params={model.num_params()/1e6:.2f}M"
    )

    t0 = time.time()
    for step in range(args.steps):
        # Apply the scheduled learning rate for this step.
        lr = lr_at(step, args.steps, args.lr, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr

        x, y = get_batch(train_data, cfg, args.batch_size, device)

        _, loss = model(x, y)          # forward: predictions + how wrong they are
        opt.zero_grad(set_to_none=True)  # clear last step's gradients
        loss.backward()                # backward: d(loss)/d(every parameter)
        # Clip the global gradient norm. A single pathological batch can
        # otherwise produce an enormous update that destroys the run.
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()                     # nudge every parameter downhill

        if step % args.eval_every == 0 or step == args.steps - 1:
            m = estimate_loss(model, splits, cfg, args.batch_size, device, args.eval_iters)
            print(
                f"step {step:5d} | train {m['train']:.4f} | val {m['val']:.4f} "
                f"| lr {lr:.2e} | {time.time()-t0:.0f}s"
            )

    torch.save(
        {"config": asdict(cfg), "chars": tok.chars, "model": model.state_dict()},
        args.out,
    )
    print(f"saved checkpoint -> {args.out}")

    print("\n--- sample ---")
    ctx = torch.zeros((1, 1), dtype=torch.long, device=device)
    print(tok.decode(model.generate(ctx, 400, args.temperature, args.top_k)[0].tolist()))


# ---------------------------------------------------------------------------
# SECTION 12 — Loading a checkpoint and sampling from it
# ---------------------------------------------------------------------------
# The checkpoint carries the config and the tokenizer's character list next to
# the weights, so inference reconstructs the exact model without re-reading
# the training corpus. If the vocabulary drifted, the ids would silently mean
# different characters — hence saving it.

def sample(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.out, map_location=device, weights_only=False)

    cfg = GPTConfig(**ckpt["config"])
    tok = CharTokenizer("")
    tok.chars = ckpt["chars"]
    tok.stoi = {ch: i for i, ch in enumerate(tok.chars)}
    tok.itos = {i: ch for ch, i in tok.stoi.items()}

    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])

    ids = tok.encode(args.prompt) or [0]
    ctx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(ctx, args.max_new_tokens, args.temperature, args.top_k)
    print(tok.decode(out[0].tolist()))


# ---------------------------------------------------------------------------
# SECTION 13 — CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="A minimal GPT-style language model.")
    p.add_argument("mode", choices=["train", "sample"])
    p.add_argument("--data", default="input.txt")
    p.add_argument("--out", default="minigpt.pt")
    p.add_argument("--device", default=None, help="cuda / cpu (auto-detected)")
    p.add_argument("--seed", type=int, default=1337)
    # architecture
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--n-layer", type=int, default=4)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--n-embd", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    # optimization
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--eval-iters", type=int, default=50)
    # sampling
    p.add_argument("--prompt", default="\n")
    p.add_argument("--max-new-tokens", type=int, default=500)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)

    args = p.parse_args()
    (train if args.mode == "train" else sample)(args)


if __name__ == "__main__":
    main()
