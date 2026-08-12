# minigpt — a basic LLM in Python, explained

`minigpt.py` is a complete, from-scratch GPT-style language model in ~400 lines:
tokenizer, transformer, training loop, and text generation. It uses only PyTorch
tensor primitives — no `nn.Transformer`, no HuggingFace, nothing that hides the
interesting parts.

It is architecturally the same thing as GPT-3 or Claude. The differences are
scale (0.8M parameters here vs. hundreds of billions), the tokenizer (characters
vs. subwords), the data (1MB of Shakespeare vs. trillions of tokens), and the
post-training that turns a raw next-token predictor into an assistant. The
mechanism is identical.

## Running it

```bash
pip install torch

python minigpt.py train --steps 2000            # downloads corpus, trains, saves minigpt.pt
python minigpt.py sample --prompt "ROMEO:"      # generate from the checkpoint
```

Defaults train a 4-layer, 4-head, 128-dim model with a 128-token context.
On CPU that's roughly 10 minutes for 2000 steps. Useful knobs:

```bash
python minigpt.py train --n-layer 6 --n-embd 256 --block-size 256 --steps 5000
python minigpt.py sample --temperature 0.5 --top-k 20 --max-new-tokens 1000
```

Any UTF-8 text file works: `--data mytext.txt`.

### What to expect

A reference run with the defaults (4 layers, 128-dim, 0.82M parameters, 2000
steps, ~8 minutes on 4 CPU threads):

```
step     0 | train 4.2177 | val 4.2173
step   500 | train 2.3493 | val 2.3684
step  1000 | train 2.1308 | val 2.1664
step  1500 | train 1.9988 | val 2.0663
step  1999 | train 1.9381 | val 2.0087
```

At val ≈ 2.0 the model has clearly learned the *structure* of the corpus —
capitalized speaker names followed by a colon, blank-line stanza breaks,
plausible word and line lengths — while most individual words are still not real
English. Train and val fall together throughout, so nothing is overfitting yet;
this model is too small for the data, not too big. Push toward the ~1.5 range
with more capacity and more steps:

```bash
python minigpt.py train --n-layer 6 --n-head 6 --n-embd 384 --block-size 256 --steps 5000
```

---

## The one idea everything else serves

A language model does exactly one thing: **given a sequence of tokens, predict a
probability distribution over the next token.** That's it. Everything below is
machinery for making that prediction accurate, and then for sampling from it
repeatedly to produce text.

It's worth pausing on why that single objective is enough. To predict the next
token well across a large corpus you have to model spelling, grammar, discourse
structure, who is speaking, what they said earlier, and — at scale — facts about
the world. The training signal is free: every position in every document is a
labelled example, with the label being the token that actually came next.

---

## Section 1 — Configuration (`GPTConfig`)

A dataclass holding every architectural choice: vocabulary size, context length
(`block_size`), depth (`n_layer`), number of attention heads, width (`n_embd`),
and dropout.

This exists so the model is *fully described by a small struct*. It gets saved
into the checkpoint, so loading never has to guess the shape of the weights it's
restoring.

Most config/weight mismatches are caught loudly: `load_state_dict` defaults to
`strict=True` and raises on any missing key, extra key, or shape mismatch, so a
wrong `n_layer`, `n_embd` or `block_size` crashes immediately. The one to watch
is **`n_head`**, which changes no parameter shape anywhere — `qkv` is
`Linear(n_embd, 3*n_embd)` regardless of head count, and only the `.view()` that
splits heads differs. Loading 4-head weights into an 8-head config therefore
succeeds silently and computes something else (measured on the reference run:
val 2.019 -> 2.065). Storing the config in the checkpoint is what makes that
unrepresentable.

The constraint that matters: `n_embd` must be divisible by `n_head`, because the
width is split evenly across heads.

## Section 2 — Tokenizer (`CharTokenizer`)

Neural networks consume numbers, not text. The tokenizer is the invertible map
between the two.

This one is character-level: it collects every distinct character in the corpus,
sorts them (so the mapping is deterministic and old checkpoints stay valid), and
assigns each an integer. Shakespeare gives 65 tokens — 26 letters in two cases,
digits, punctuation, whitespace.

- `encode("hi") -> [46, 47]`
- `decode([46, 47]) -> "hi"`

Real LLMs use **byte-pair encoding** with 50k–200k subword tokens, where `" the"`
is one token and a rare word splits into several pieces. Subwords are strictly
better in production — sequences are ~4x shorter for the same text, so the
quadratic attention cost drops by ~16x, and the model doesn't have to spend
capacity learning to spell. Characters are used here because the whole mapping
fits in five lines you can read, and because a 65-token vocabulary keeps the
embedding table tiny.

**Consequence to keep in mind:** a char-level model must learn spelling from
scratch. Early in training the output is letter soup; that's expected, not a bug.

## Section 3 — Data and batching (`load_text`, `make_splits`, `get_batch`)

The entire corpus is encoded into one long 1-D tensor of token ids. A training
batch is `B` random windows of length `block_size` cut out of that stream, paired
with the same windows **shifted one position left**:

```
stream:  [ ... F i r s t   C i t i z e n ... ]
x:         F i r s t   C i t i z e
y:         i r s t   C i t i z e n
```

That one-position shift *is* the entire supervision signal. At position 0 the
model sees `F` and must predict `i`; at position 4 it sees `First` and must
predict `` ``. One window of length 128 therefore yields 128 training examples
simultaneously, all computed in a single forward pass.

`make_splits` holds out the last 10% for validation. The split is **contiguous,
not random**, and that's deliberate: with a sliding-window sampler, randomly
interleaved train/val positions would share overlapping context, and the
validation loss would be optimistically biased — you'd be measuring memorization
and calling it generalization.

## Section 4 — Causal self-attention (`CausalSelfAttention`)

The one mechanism that makes a transformer a transformer. It lets every position
look back at earlier positions and pull in whatever it needs.

Each token emits three vectors, all learned linear projections of its current
representation:

| vector | intuition |
|---|---|
| **query** | "what am I looking for?" |
| **key** | "what do I offer?" |
| **value** | "what do I hand over if I'm selected?" |

The affinity between positions `i` and `j` is the dot product `q_i · k_j`.
Softmax over `j` turns those raw scores into weights summing to 1, and the output
at `i` is the weighted average of the values. So a position that needs to know
"who is speaking" emits a query that matches speaker-name keys, and copies that
information into itself.

Three details in the code carry real weight:

**Scaling by `1/sqrt(head_dim)`.** A dot product of two `d`-dimensional random
vectors has variance proportional to `d`. Without the scaling, wide heads produce
huge logits, softmax saturates into a near one-hot, and the gradient through it
goes to zero. This is the difference between a model that trains and one that
doesn't.

**The causal mask.** `mask[i, j] = 1` only when `j <= i`. Future positions are
set to `-inf` before the softmax, so they receive exactly zero weight. Without
this, position 5 could simply read token 6 off the input and report it as its
prediction — training loss would collapse to zero and the model would be
worthless at generation time, when the future genuinely doesn't exist. It's
registered as a `buffer`, not a parameter: it moves with `.to(device)` but is
never trained.

**Multiple heads.** With `n_head=4`, the 128-dim space is split into four 32-dim
subspaces, each running the whole query/key/value computation independently. One
head can learn to track subject-verb agreement while another tracks quotation
marks and a third does simple positional copying. The reshape to
`(B, n_head, T, head_dim)` puts heads in a batch dimension, so all of them are
computed in one matmul.

The `qkv` projection is fused: one `Linear(n_embd, 3*n_embd)` instead of three
separate ones. Mathematically identical, meaningfully faster.

**Cost:** this step is `O(T²)` in the sequence length — every position attends to
every earlier one. That quadratic term is the reason long context windows are
expensive and the subject of most efficiency research (FlashAttention, sliding
windows, linear attention, state-space models).

## Section 5 — Feed-forward network (`FeedForward`)

Attention *moves* information between positions, but it's a weighted average — on
its own it can't compute much. The MLP is where per-token computation happens:
expand to 4x width, apply a GELU nonlinearity, project back down. It runs
independently and identically on every position.

Two facts worth knowing: roughly two thirds of a transformer's parameters live
here, and this is where mechanistic-interpretability work generally locates
factual knowledge — the expand-and-project structure behaves like a key-value
memory.

The 4x expansion ratio is convention inherited from the original transformer
paper. GELU is a smooth ReLU used by GPT-2/3 onward.

## Section 6 — The block (`Block`)

One transformer block is: **communicate** (attention), then **think** (MLP). Stack
`n_layer` of them and you have the model's trunk. Two structural choices do the
heavy lifting:

**Residual connections** — `x = x + attn(...)` rather than `x = attn(...)`. Each
sublayer learns a *correction* to a shared "residual stream" instead of replacing
it. The payoff is the gradient path: because the derivative of `x + f(x)` includes
an identity term, gradients reach layer 0 undiminished no matter how deep the
stack. Without residuals, transformers past a few layers don't train.

**Pre-normalization** — LayerNorm is applied *inside* the branch
(`x + attn(ln(x))`), not after the addition. This leaves the residual path
completely clean, with no normalization on it. The original 2017 transformer used
post-norm and needed careful learning-rate warmup to converge at all; pre-norm is
why modern deep transformers train stably. Every current LLM uses it.

LayerNorm itself normalizes each token's vector to zero mean and unit variance
across its features, then applies a learned scale and shift. It keeps activations
in a well-behaved range as they pass through dozens of layers.

## Section 7 — The full model (`GPT`)

The forward pass in full:

```
token ids (B, T)
  -> token embeddings + position embeddings     (B, T, n_embd)
  -> block 1 -> block 2 -> ... -> block N       (B, T, n_embd)
  -> final LayerNorm
  -> linear head                                (B, T, vocab_size)
```

**Token embeddings** are a learned lookup table: id -> vector. The table *is* the
model's notion of what each token means.

**Position embeddings** exist because attention is permutation-invariant — it sees
an unordered set, not a sequence. Shuffle the input and the attention output
shuffles identically. A learned per-slot embedding, added to the token embedding,
is what tells the model about order. (Modern models mostly use rotary embeddings
instead, which encode *relative* position and extrapolate to longer contexts;
learned absolute embeddings are simpler and hard-cap you at `block_size`.)

**Weight tying:** `self.head.weight = self.tok_emb.weight` — the input embedding
table and the output projection are literally the same matrix. This saves
parameters and reliably improves loss, on the reasoning that "the vector meaning
token *t*" and "the direction that predicts token *t*" ought to agree.

**Initialization** is `normal(0, 0.02)`, with GPT-2's extra refinement: the two
projections that write *into* the residual stream are scaled down by
`1/sqrt(2 * n_layer)`. Each block adds to the stream twice, so without this the
stream's variance grows with depth and deep models start off badly conditioned.

**Output:** `logits` of shape `(B, T, vocab_size)` — an unnormalized score for
every possible next token, at every position, for every sequence in the batch.

### Section 7b — The loss

```python
loss = F.cross_entropy(logits.view(B*T, -1), targets.reshape(B*T))
```

Cross-entropy is the negative log-probability the model assigned to the token
that actually came next, averaged over all `B*T` positions. Minimizing it means
"put more probability mass on what really happened."

Useful reference points for a 65-token vocabulary:

- **~4.17** (`ln 65`) — uniform random guessing. Training starts here.
- **~2.5** — the model has learned character frequencies and basic bigrams.
- **~1.5** — recognizable English-shaped words, correct play formatting.
- **e^loss** is *perplexity*, roughly "how many tokens is the model effectively
  choosing between." Loss 1.5 means it's about as uncertain as a fair 4.5-way
  choice at each character.

## Section 8 — Generation (`generate`)

Autoregressive decoding, the loop that turns a predictor into a generator:

1. Feed the current context through the model.
2. Take the logits at the **last** position only (the other positions predict
   tokens we already have).
3. Divide by `temperature`, optionally truncate to top-k, softmax to get
   probabilities.
4. **Sample** one token from that distribution and append it.
5. Repeat.

**Temperature** rescales the logits before the softmax. `< 1` sharpens the
distribution — safer, more repetitive, more likely to loop. `> 1` flattens it —
more surprising, more incoherent. `0.7–0.9` is the usual sweet spot. At exactly 0
you'd get greedy argmax decoding (the code clamps the divisor to avoid dividing
by zero).

**Top-k** truncates to the `k` most likely tokens before sampling. Without it,
the long tail of thousands of near-zero-probability tokens collectively holds
non-trivial mass, and one unlucky draw derails the whole continuation — the
sampled token becomes context for everything after it. (Production systems more
often use nucleus/top-p sampling, which keeps the smallest set of tokens whose
cumulative probability exceeds `p`; same motivation, adaptive cutoff.)

**Note the inefficiency:** each step re-runs the entire prefix through the model,
making generation `O(n²)`. Real inference engines add a **KV cache** — keys and
values for earlier positions never change, so you store and reuse them, and each
new token costs one position's worth of work. That's an optimization, not a
change in behaviour; it's omitted here because it obscures the mechanism.

The context is cropped to the last `block_size` tokens, since there are only that
many position embeddings. The model literally cannot see further back — this is
what a "context window" is.

## Section 9 — Evaluation (`estimate_loss`)

A single batch's training loss is noisy and is measured with dropout active.
This averages several batches with `model.eval()` set, on both splits.

The `train`/`val` gap is your overfitting readout. While they fall together,
keep training. When val flattens or rises while train keeps dropping, the model
has started memorizing — get more data, or shrink the model, or raise dropout.

## Section 10 — Optimizer and schedule

**AdamW** with `betas=(0.9, 0.95)`. Adam keeps a per-parameter running estimate
of gradient mean and variance and normalizes the step size by them, which is what
makes it robust when different layers have wildly different gradient magnitudes.
The `0.95` second-moment beta (vs. the `0.999` default) is transformer
convention: a shorter memory copes better with language modelling's sharp
gradient spikes.

**Selective weight decay.** Decay is applied only to matrices (embeddings, Linear
weights — `dim >= 2`), never to biases or LayerNorm gains. Those 1-D parameters
control activation scale, and shrinking them toward zero just fights the network.
Applying decay uniformly is a common, quiet performance bug.

**Warmup + cosine decay.** The first ~100 steps ramp the LR linearly from near
zero, because gradients at initialization are large and badly scaled and one
oversized early step can poison the run. After that, a cosine curve anneals down
to 10% of peak so the run settles into a minimum instead of bouncing around it.

## Section 11 — The training loop

Stripped of logging, every deep-learning training loop ever written is these five
lines:

```python
_, loss = model(x, y)                                    # forward
opt.zero_grad(set_to_none=True)                          # clear stale gradients
loss.backward()                                          # backward: d(loss)/d(param)
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # clip
opt.step()                                               # update
```

`loss.backward()` is where autograd walks the graph PyTorch recorded during the
forward pass and computes the gradient of the loss with respect to every
parameter. `opt.step()` nudges each one downhill.

`zero_grad` matters because PyTorch *accumulates* gradients by default. Forget it
and you're stepping on the sum of every batch so far — a classic silent bug.

**Gradient clipping** rescales the whole gradient vector if its norm exceeds 1.0.
One pathological batch can otherwise produce an enormous update that destroys
hours of training in a single step. It's cheap insurance and effectively
universal in LLM training.

## Sections 12–13 — Checkpointing and CLI

The checkpoint stores three things together: the config, the tokenizer's
character list, and the weights. Saving the vocabulary alongside the weights is
not optional. If the corpus changed and the character set drifted, `tok_emb`
still has shape `(vocab_size, n_embd)` — so `strict=True` loading passes without
complaint — but the same integer ids now mean different characters. The output
is structurally intact and completely unreadable, the model's learned patterns
rendered through a scrambled alphabet:

```
ROMEO:QHUjNzYXRyJSa,M,XaJZPXM,VYXM,VXlVXhYZXhTVcjj:EbsEf;UjWzYXhyVXMJXDzM
```

Note the recurring `XM`/`Xh` motifs and the colon-then-linebreak pattern: that is
learned Shakespeare structure, mapped onto the wrong characters. No exception is
raised at any point.

---

## What real LLMs add on top

The architecture above is genuinely the architecture. What separates it from a
frontier model:

| | minigpt | frontier LLM |
|---|---|---|
| Parameters | ~0.8M | 10¹¹–10¹² |
| Context | 128 tokens | 100k–1M+ |
| Tokenizer | 65 characters | ~100k BPE subwords |
| Training data | 1MB | 10¹³+ tokens |
| Positions | learned absolute | rotary (RoPE) |
| Norm | LayerNorm | RMSNorm |
| Activation | GELU | SwiGLU |
| Attention | dense causal | grouped-query + FlashAttention |
| Sparsity | dense | often mixture-of-experts |
| Inference | recompute prefix | KV cache, batching, quantization |
| Training | one CPU/GPU | thousands of GPUs, months |

Most of those are efficiency refinements to the same computation. The one
genuinely different thing is **post-training**: a model trained as above is a
*base model* — it continues text, it does not answer questions. Turning it into
an assistant takes supervised fine-tuning on instruction/response pairs followed
by preference-based reinforcement learning (RLHF and successors). That stage is
what makes an LLM helpful, and it's a separate discipline from everything in
this file.

## Suggested experiments

1. **Set `n_layer = 1`.** Watch the loss plateau higher. Depth is what allows
   composition — one layer can only do one round of information movement.
2. **Comment out the causal mask.** Training loss will crash toward zero and
   generation will be garbage. This is the most instructive single-line break in
   the file.
3. **Comment out the `1/sqrt(head_dim)` scaling.** Convergence gets noticeably
   worse; the effect grows with `n_embd`.
4. **Sample at `--temperature 0.1` and `--temperature 1.5`.** One loops, the
   other dissolves.
5. **Swap in your own `--data`.** Any UTF-8 text works — code, chat logs, a
   novel. Watch what structure the model picks up first: whitespace and
   punctuation, then word shapes, then long-range formatting.
