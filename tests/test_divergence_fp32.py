import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
import divergence_fp32 as D  # noqa: E402


class Tiny(torch.nn.Module):
    """Logits favour token (last id + 1) mod V, with a deliberate tie between tokens 3 and 4 after id 2."""
    def __init__(self, vocab=8):
        super().__init__()
        self.vocab = vocab
        self.w = torch.nn.Parameter(torch.zeros(1))

    def forward(self, ids):
        last = ids[0, -1].item()
        logits = torch.full((1, ids.shape[1], self.vocab), -1.)
        logits[0, -1, (last + 1) % self.vocab] = 2.
        if last == 2:
            logits[0, -1, 4] = 2.
        return type("Out", (), {"logits": logits})()


def test_score_reports_gap_and_argmax():
    m = Tiny()
    row = D.score(m, dict(prompt="p", family="qwen", k=1, prompt_tokens=[0], prefix=[1], target_token=2, arm_token=5))
    assert row["fp32_gap_target_minus_arm"] == 3. and row["fp32_argmax_is"] == "target"
    tie = D.score(m, dict(prompt="p", family="qwen", k=1, prompt_tokens=[1], prefix=[2], target_token=3, arm_token=4))
    assert tie["fp32_gap_target_minus_arm"] == 0. and tie["fp32_top1_minus_top2"] == 0.


def test_cases_file_is_well_formed():
    cases = json.loads((ROOT/"experiments/divergence/cases.json").read_text())
    assert len(cases) == 173 and {c["family"] for c in cases} == {"qwen", "llama"}
    assert all(c["target_token"] != c["arm_token"] and len(c["prefix"]) == c["k"] for c in cases)
    assert any(c["prompt"] == "mbpp:70" for c in cases)


class TinyKeep(Tiny):
    """Like Tiny but takes logits_to_keep, as transformers' causal LMs do; records what it was given."""
    def forward(self, ids, logits_to_keep=0):
        self.keep = logits_to_keep
        out = super().forward(ids)
        out.logits = out.logits[:, -logits_to_keep:] if logits_to_keep else out.logits
        return out


def test_score_asks_only_for_last_logits():
    m = TinyKeep()
    row = D.score(m, dict(prompt="p", family="qwen", k=1, prompt_tokens=[0, 3], prefix=[1], target_token=2, arm_token=5))
    assert m.keep == 1 and row["fp32_gap_target_minus_arm"] == 3. and row["fp32_argmax_is"] == "target"
