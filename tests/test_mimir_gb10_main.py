"""The GB10 run of scenario 6 (parts A and B): trial, both parts on tiny models with DFlash as an arm, resume, packing, scoring, package."""
from functools import partial
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
from transformers import Qwen3Config

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"tests"), str(ROOT/"gb10")]

import dflash_baseline as D  # noqa: E402
import mimir_engine as M  # noqa: E402
import mimir_gb10_main as G  # noqa: E402
import mimir_score6 as S6  # noqa: E402
import mimir_session as X  # noqa: E402
from test_mimir import EOS, LIMIT, one_thread, setting  # noqa: E402,F401
from test_mimir6 import TIMES, fake  # noqa: E402

ARMS = dict(A={X.TARGET, "suffix_decoding+mem_all", "tuned64_cost", "mimir64_cost"})
ARMS["B"] = ARMS["A"] | {"token_recycling", "dflash"}


@pytest.fixture(scope="module")
def dflash(setting):  # noqa: F811
    torch.manual_seed(1)
    d = D.Drafter(Qwen3Config(vocab_size=48, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                              block_size=5, dflash_config=dict(mask_token_id=46, target_layer_ids=[0]))).eval()
    return lambda prompt, limit=LIMIT: D.generate(d, setting[1], prompt, EOS, limit)


@pytest.mark.parametrize("part", ["A", "B"])
def test_a_part_runs_checks_resumes_and_scores(part, setting, dflash, tmp_path, monkeypatch):  # noqa: F811
    q, p, prompts, gold, documents = setting
    name = G.PARTS[part]
    for arms in ("SPEED", "SCENARIO6", "OLD_RULE"):         # no clock in any decision
        monkeypatch.setattr(M, arms, {k: replace(v, stop="") for k, v in getattr(M, arms).items()})
    monkeypatch.setattr(G, "SHORTEST_BLOCK", 0.)

    def go(root, left=lambda: 1e9):
        (root/part).mkdir(parents=True, exist_ok=True)
        (root/part/"manifest.json").write_text(json.dumps(dict(setting=name, revision="r")))
        return G.experiment(root/part, name, prompts, documents[:26], EOS, q, p, LIMIT, tmp_path/"build", dflash if part == "B" else None, left, trial=5)
    with torch.inference_mode():
        assert go(tmp_path/"whole")
        left = iter([1e9] * 8 + [0.] * 99)          # the trial and three prompts of the main run
        assert not go(tmp_path/"cut", lambda: next(left))
        done = len(list((tmp_path/"cut"/part/name).glob("*.json")))
        assert 0 < done < 6 and go(tmp_path/"cut")
    one, two = ([json.loads(f.read_bytes()) for f in sorted((tmp_path/r/part/name).glob("*.json"))] for r in ("whole", "cut"))
    for a, b, (pid, _, _) in zip(one, two, prompts, strict=True):
        assert a["id"] == pid and set(a["runs"]) == ARMS[part] and a["weights"] == b["weights"] and not a["outputs"]
        assert all(r["tokens"] == gold[pid] for x in (a, b) for r in x["runs"].values())
        assert [r["calls"] for k, r in a["runs"].items() if "calls" in r] == [r["calls"] for k, r in b["runs"].items() if "calls" in r]
    G.finish(tmp_path/"whole")
    from zipfile import ZipFile
    with ZipFile(tmp_path/"whole"/G.ARCHIVE) as z:
        assert {"scores.json", "report.md", "per_prompt.csv", "calls.jsonl", f"{part}/manifest.json", f"{part}/{name}/005.json", f"{part}/trial/004.json"} <= set(z.namelist())
    assert G.status(tmp_path/"whole", [part]) == 0


def test_a_bad_dflash_set_up_stops_after_the_trial():
    rows = [dict(id="a", clock=[0, 9], outputs={}, drafts={}, runs=dict(dflash=dict(tokens=[1] * 100, counts=dict(rounds=80, wall_ms=1000.))))]
    with pytest.raises(SystemExit):
        G.trial_report(rows, 200)
    rows[0]["runs"]["dflash"]["counts"]["rounds"] = 25
    G.trial_report(rows, 200)
    rows[0]["outputs"] = dict(dflash=dict(reference_minus_other=.5))
    with pytest.raises(SystemExit):
        G.trial_report(rows, 200)


def rows_of(part, times):
    out = fake(G.PARTS[part], times)
    for r in out:
        if part == "B":
            ms = times["dflash"]
            r["runs"]["dflash"] = dict(tokens=[1] * 100, rounds=[], counts=dict(wall_ms=ms, prefill_ms=1., verify_ms=1., draft_ms=1., draft_forwards=23, rounds=23))
    return out


def test_verdicts():
    times = TIMES | {"mimir64_cost": 1500., "tuned64_cost": 1505., "suffix_decoding+mem_all": 3300., "token_recycling": 2700., "dflash": 1900.}
    parts = {"holdout_gb10": (rows_of("A", times), None), "llama_gb10": (rows_of("B", times), None)}
    s = S6.score(parts)
    assert s["verdicts"] == {f"P{i}": True for i in range(169, 178)}, s["verdicts"]
    a, b = (s["settings"][x]["submission_threshold"] for x in parts)
    assert a["passed"] and b["passed"] and a["strongest"] == "suffix_decoding+mem_all" and b["strongest"] == "dflash" and a["complete"]
    text = S6.markdown(s)
    assert "DFlash" in text and text.count("Ngưỡng 28/12") == 2
    s = S6.score({"llama_gb10": (rows_of("B", times | {"dflash": 1550.}), None)})
    assert not s["verdicts"]["P175"] and not s["verdicts"]["P174"] and "P176" not in s["verdicts"]
    assert not s["settings"]["llama_gb10"]["submission_threshold"]["passed"]


def test_inputs_and_models(tmp_path, monkeypatch):
    for part, total in G.TOTAL.items():
        plain = G.workload(part)
        (tmp_path/f"{part}.json.gz").write_bytes(G.freeze(part))
        monkeypatch.setattr(G, "INPUTS", tmp_path)
        frozen = G.workload(part)
        monkeypatch.setattr(G, "INPUTS", ROOT/"inputs")
        assert len(plain[0]) == total and [tuple(x) for x in plain[0]] == frozen[0] and [list(d) for d in plain[1]] == frozen[1] and tuple(plain[2:]) == frozen[2:]
        pinned = G.revisions(part)
        assert set(pinned) <= set(G.SIZE_GB) and all(len(r) == 40 for r in pinned.values()) and (D.REPO in pinned) == (part == "B")
        trial = G.spread(plain[0])
        assert len({i for i, _, _ in trial}) == 10 and {d for _, d, _ in trial} == {d for _, d, _ in plain[0]}


def test_the_run_command_from_start_to_zip(setting, tmp_path, monkeypatch):  # noqa: F811
    """`run` itself, with tiny models where it would load the real ones"""
    import device_profile
    import suffix_lab.runtime as R
    q, p, prompts, gold, documents = setting
    d = D.Drafter(Qwen3Config(vocab_size=48, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                              block_size=5, dflash_config=dict(mask_token_id=46, target_layer_ids=[0]))).eval()
    prompts = [(i, "math500" if k % 2 else "gsm8k", t) for k, (i, _, t) in enumerate(prompts)]
    monkeypatch.setattr(G, "workload", lambda part: (prompts, documents[:26], EOS, dict.fromkeys(G.SIZE_GB, "r")))
    monkeypatch.setattr(G.G, "cached", lambda name, pinned: Path(name))
    monkeypatch.setattr(R, "load_model", lambda *a, **k: q)
    monkeypatch.setattr(R, "load_target", lambda *a, **k: (p, "fp16", None))
    monkeypatch.setattr(D, "load", lambda *a, **k: d)
    monkeypatch.setattr(device_profile, "check", lambda torch: ["GB10"])
    monkeypatch.setattr(G, "SHORTEST_BLOCK", 0.)
    monkeypatch.setattr(G, "TRIAL", 4)
    monkeypatch.setitem(G.TOTAL, "B", 6)
    monkeypatch.setattr(G, "LIMIT", LIMIT)
    monkeypatch.setattr(G.experiment, "__defaults__", (None, G.experiment.__defaults__[1], 4))
    G.run(tmp_path, "B", "abc")
    manifest = json.loads((tmp_path/"B/manifest.json").read_text())
    assert set(manifest["arms"]) == ARMS["B"] and manifest["arms"]["dflash"]["block"] == 5 and "driver" in manifest["machine"]
    rows = [json.loads(f.read_bytes()) for f in sorted((tmp_path/"B/llama_gb10").glob("*.json"))]
    assert len(rows) == 6 and all(x["tokens"] == gold[r["id"]] for r in rows for x in r["runs"].values())
    assert (tmp_path/G.ARCHIVE).is_file() and (tmp_path/"report.md").is_file()
    G.run(tmp_path, "B", "abc")         # finished: nothing to do
    (tmp_path/"B/status.json").unlink()
    with pytest.raises(SystemExit):
        G.run(tmp_path, "B", "other")
