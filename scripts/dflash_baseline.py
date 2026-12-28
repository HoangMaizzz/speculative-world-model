"""DFlash (Chen, Liang, Liu, ICML 2026) as an arm of our own sessions: same process, same FP16 target, same timer as every other arm.

Model and greedy loop follow the official code, github.com/z-lab/dflash @ 1a3834c, dflash/model.py (MIT License, Copyright (c) 2026 Z Lab),
which needs transformers 5; this file runs the same computation on transformers 4.53.3. tests/test_dflash.py holds outputs of the official
code on small random models: tokens and accepted lengths must be equal.

Per round: the drafter (5 layers, 1.05 B parameters) sees features of five target layers for the newly accepted tokens and one block of
[last token, mask, ..., mask], and fills the block in one pass; the target checks the block and keeps the longest greedy prefix.
Drafter in BF16, its published format; the target in FP16 like everywhere else. Block size, layers and mask token come from its config."""

from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from transformers import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import (ALL_ATTENTION_FUNCTIONS, Qwen3Config, Qwen3MLP, Qwen3RMSNorm, Qwen3RotaryEmbedding, rotate_half)

from consensus_tree_core import sync

ARM = "dflash"
REPO = "z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat"


def setting(config, name, default=None):
    return (getattr(config, "dflash_config", None) or {}).get(name, getattr(config, name, default))


class Attention(nn.Module):
    """Queries from the block; keys and values from the target's features followed by the block, no causal mask"""
    is_causal = False

    def __init__(self, c, index):
        super().__init__()
        self.index, self.head_dim = index, getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        self.num_key_value_groups, self.scaling = c.num_attention_heads // c.num_key_value_heads, self.head_dim ** -.5
        self.q_proj = nn.Linear(c.hidden_size, c.num_attention_heads * self.head_dim, bias=c.attention_bias)
        self.k_proj = nn.Linear(c.hidden_size, c.num_key_value_heads * self.head_dim, bias=c.attention_bias)
        self.v_proj = nn.Linear(c.hidden_size, c.num_key_value_heads * self.head_dim, bias=c.attention_bias)
        self.o_proj = nn.Linear(c.num_attention_heads * self.head_dim, c.hidden_size, bias=c.attention_bias)
        self.q_norm, self.k_norm = Qwen3RMSNorm(self.head_dim, eps=c.rms_norm_eps), Qwen3RMSNorm(self.head_dim, eps=c.rms_norm_eps)

    def forward(self, x, features, rotary, cache):
        def heads(t):
            return t.view(*t.shape[:2], -1, self.head_dim)
        both = torch.cat([features, x], 1)
        q, k, v = self.q_norm(heads(self.q_proj(x))).transpose(1, 2), self.k_norm(heads(self.k_proj(both))).transpose(1, 2), heads(self.v_proj(both)).transpose(1, 2)
        cos, sin = (r.unsqueeze(1) for r in rotary)
        n = q.shape[2]
        q, k = q * cos[..., -n:, :] + rotate_half(q) * sin[..., -n:, :], k * cos + rotate_half(k) * sin
        k, v = cache.update(k, v, self.index)
        out, _ = ALL_ATTENTION_FUNCTIONS["sdpa"](self, q, k, v, None, dropout=0., scaling=self.scaling)
        return self.o_proj(out.reshape(*x.shape[:2], -1))


class Layer(nn.Module):
    def __init__(self, c, index):
        super().__init__()
        self.self_attn, self.mlp = Attention(c, index), Qwen3MLP(c)
        self.input_layernorm, self.post_attention_layernorm = Qwen3RMSNorm(c.hidden_size, eps=c.rms_norm_eps), Qwen3RMSNorm(c.hidden_size, eps=c.rms_norm_eps)

    def forward(self, x, features, rotary, cache):
        x = x + self.self_attn(self.input_layernorm(x), features, rotary, cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class Drafter(nn.Module):
    def __init__(self, c):
        super().__init__()
        if set(getattr(c, "layer_types", None) or ["full_attention"]) != {"full_attention"} or getattr(c, "is_causal", False) or setting(c, "conv_kernel_size"):
            raise ValueError("Only the first DFlash architecture with full attention is supported")
        self.config, self.block = c, int(setting(c, "block_size", 16))
        self.mask, self.target_layers = int(setting(c, "mask_token_id")), tuple(setting(c, "target_layer_ids"))
        self.scale, self.multiplier, self.cap = (float(setting(c, n, d) or 0) for n, d in (("input_embedding_scale", 1.), ("output_multiplier", 1.), ("final_logit_softcapping", 0.)))
        self.layers = nn.ModuleList(Layer(c, i) for i in range(c.num_hidden_layers))
        self.fc = nn.Linear(len(self.target_layers) * c.hidden_size, c.hidden_size, bias=False)
        self.norm, self.hidden_norm = Qwen3RMSNorm(c.hidden_size, eps=c.rms_norm_eps), Qwen3RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(c)

    def forward(self, x, features, positions, cache):
        dtype = self.fc.weight.dtype
        x, features = x.to(dtype), self.hidden_norm(self.fc(features.to(dtype)))
        rotary = self.rotary_emb(x, positions)
        for layer in self.layers:
            x = layer(x, features, rotary, cache)
        return self.norm(x)

    def features(self, hidden_states):
        return torch.cat([hidden_states[i + 1] for i in self.target_layers], -1)      # entry 0 is the embedding

    def tokens(self, x, head):
        logits = head(x.to(head.weight.dtype)) * self.multiplier
        return (torch.tanh(logits / self.cap) * self.cap if self.cap > 0 else logits).argmax(-1)


def load(folder, device, dtype=torch.bfloat16):
    """The published checkpoint; every tensor must have its place."""
    from safetensors.torch import load_file
    folder = Path(folder)
    raw = json.loads((folder/"config.json").read_text())
    if "rope_theta" not in raw or raw.get("rope_scaling"):
        raise ValueError("Unexpected rotary settings in the DFlash config")
    model = Drafter(Qwen3Config(**raw))
    weights = {}
    for file in sorted(folder.glob("*.safetensors")):
        weights |= load_file(file)
    model.load_state_dict(weights, strict=True)
    model.to(dtype=dtype, device=device)
    model.rotary_emb = Qwen3RotaryEmbedding(model.config).to(device)       # its frequencies stay in full precision
    return model.eval()


def generate(drafter, p, prompt, eos, limit):
    """Greedy decoding; output and `counts` in the form of related_baselines.target_only"""
    counts, embed, head = Counter(), p.get_input_embeddings(), p.lm_head
    sync()
    start = perf_counter()
    device = p.device
    out = p(torch.tensor([list(prompt)], device=device), use_cache=True, logits_to_keep=1, output_hidden_states=True)
    cache, own = out.past_key_values, DynamicCache()
    known, tokens = len(prompt), [int(out.logits[0, -1].argmax())]        # `known`: length of the text before tokens[-1], all of it in `cache`
    features = drafter.features(out.hidden_states)
    sync()
    counts["prefill_ms"] = 1000 * (perf_counter() - start)
    while len(tokens) < limit and tokens[-1] not in eos:
        before = perf_counter()
        n = min(drafter.block, limit - len(tokens) + 1)
        block = torch.full((1, n), drafter.mask, device=device)
        block[0, 0] = tokens[-1]
        if n > 1:
            positions = torch.arange(known - features.shape[1], known + n, device=device)[None]
            x = drafter(F.embedding(block, embed.weight) * drafter.scale, features, positions, own)
            own.crop(known)
            block[:, 1:] = drafter.tokens(x[:, 1:], head)
            counts.update(draft_forwards=1, draft_tokens=n - 1)
        sync()
        drafted = perf_counter()
        out = p(block, past_key_values=cache, use_cache=True, output_hidden_states=n > 1)
        best = out.logits[0].argmax(-1)
        accepted = int((block[0, 1:] == best[:-1]).cumprod(0).sum())
        new = best[:accepted + 1].tolist()
        new = new[:next((i + 1 for i, t in enumerate(new) if t in eos), len(new))][:limit - len(tokens)]
        tokens += new
        known += len(new)
        cache.crop(known)
        if n > 1:
            features = drafter.features(out.hidden_states)[:, :len(new)]
        sync()
        counts.update(rounds=1, accepted=min(accepted, len(new)), draft_ms=1000 * (drafted - before), verify_ms=1000 * (perf_counter() - drafted))
    sync()
    counts["wall_ms"] = 1000 * (perf_counter() - start)
    return dict(tokens=tokens, counts=dict(counts), rounds=[])
