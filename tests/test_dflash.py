"""The DFlash arm against outputs of the official code (tests/data/dflash_reference.*: small random models, run on transformers 5.25)."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src")]

from benchmark_dllm_ar32 import decode_ar  # noqa: E402
import dflash_baseline as D  # noqa: E402


@pytest.fixture(scope="module")
def reference():
    torch.set_num_threads(1)
    ref = json.loads((ROOT/"tests/data/dflash_reference.json").read_text())
    with np.load(ROOT/"tests/data/dflash_reference.npz") as z:
        weights = {side: {k.split("/", 1)[1]: torch.from_numpy(z[k]) for k in z.files if k.startswith(side + "/")} for side in ("target", "drafter")}
    config = LlamaConfig(**ref["target"])
    config._attn_implementation = "sdpa"
    p = LlamaForCausalLM(config).eval()
    p.load_state_dict(weights["target"], strict=True)
    d = D.Drafter(Qwen3Config(**ref["drafter"])).eval()
    d.load_state_dict(weights["drafter"], strict=True)
    return ref, weights, p, d


def test_equal_to_the_official_code(reference, monkeypatch):
    ref, _, p, d = reference
    seen, tokens = [], D.Drafter.tokens
    monkeypatch.setattr(D.Drafter, "tokens", lambda self, x, head: seen.append(tokens(self, x, head)) or seen[-1])
    lengths = set()
    with torch.inference_mode():
        for run in ref["runs"]:
            seen.clear()
            out = D.generate(d, p, run["prompt"], set(run["stop"] or ()), run["limit"])
            assert out["tokens"] == run["tokens"] and [x[0].tolist() for x in seen] == run["drafts"]
            c = out["counts"]
            assert c.get("rounds", 0) == len(run["accepted"]) and 1 + sum(run["accepted"]) == len(run["tokens"])
            assert c.get("draft_forwards", 0) == len(run["drafts"])
            lengths |= set(run["accepted"])
            plain = decode_ar(p, run["prompt"], set(run["stop"] or ()), run["limit"])["token_ids"]
            assert out["tokens"] == plain                     # and to the target alone
    assert lengths >= {1, 2, 3, 6}


def test_checkpoint_folder_loads_strictly(reference, tmp_path):
    from safetensors.torch import save_file
    ref, weights, p, d = reference
    (tmp_path/"config.json").write_text(json.dumps(ref["drafter"]))
    save_file({k: v.clone() for k, v in weights["drafter"].items()}, tmp_path/"model.safetensors")
    same = D.load(tmp_path, "cpu", torch.float32)
    run = max(ref["runs"], key=lambda r: len(r["accepted"]))
    with torch.inference_mode():
        assert D.generate(same, p, run["prompt"], set(run["stop"] or ()), run["limit"])["tokens"] == run["tokens"]
    half = D.load(tmp_path, "cpu")
    assert half.fc.weight.dtype == torch.bfloat16 and half.rotary_emb.inv_freq.dtype == torch.float32
    broken = dict(weights["drafter"])
    broken.pop("fc.weight")
    save_file({k: v.clone() for k, v in broken.items()}, tmp_path/"model.safetensors")
    with pytest.raises(RuntimeError):
        D.load(tmp_path, "cpu")


def test_the_published_shape_has_the_published_size():
    with torch.device("meta"):
        d = D.Drafter(Qwen3Config(vocab_size=128256, hidden_size=4096, intermediate_size=12288, num_hidden_layers=5, num_attention_heads=32, num_key_value_heads=8,
                                  head_dim=128, block_size=10, num_target_layers=32, dflash_config=dict(mask_token_id=128002, target_layer_ids=[1, 8, 15, 22, 29])))
    assert sum(x.numel() for x in d.parameters()) == 1048626432      # model page, 21/10/2026
