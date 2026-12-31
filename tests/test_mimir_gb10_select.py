"""The GB10 run of scenarios 10 and 12: each part from start to ZIP on tiny models, resume, part C on the targets of part A, frozen inputs, package."""
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest
from transformers import Qwen3Config

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"tests"), str(ROOT/"gb10")]

import dflash_baseline as D  # noqa: E402
import frontier_e2e_core as F  # noqa: E402
import mimir_gb10_main as B  # noqa: E402
import mimir_gb10_select as G  # noqa: E402
import mimir_packs as K  # noqa: E402
import mimir_score11 as S  # noqa: E402
import mimir_session5  # noqa: E402
from test_mimir import EOS, LIMIT, one_thread, setting  # noqa: E402,F401
from test_mimir6 import EASY  # noqa: E402


@pytest.fixture
def machine(setting, tmp_path, monkeypatch):  # noqa: F811
    import device_profile
    import suffix_lab.runtime as R
    q, p, prompts, gold, documents = setting
    d = D.Drafter(Qwen3Config(vocab_size=48, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                              block_size=5, dflash_config=dict(mask_token_id=46, target_layer_ids=[0]))).eval()
    prompts = [(i, "math500" if k % 2 else "gsm8k", t) for k, (i, _, t) in enumerate(prompts)]
    outside = [(f"out{i}", "x", t[1:] + t[:1]) for i, (_, _, t) in enumerate(prompts)]
    monkeypatch.setattr(F, "HAZARD_PRIOR", EASY)
    monkeypatch.setattr(G, "workload", lambda part: (prompts, outside, documents[2:26], documents[:26], EOS, dict.fromkeys(B.SIZE_GB, "r")))
    monkeypatch.setattr(G.G, "cached", lambda name, pinned: Path(name))
    monkeypatch.setattr(R, "load_model", lambda *a, **k: q)
    monkeypatch.setattr(R, "load_target", lambda *a, **k: (p, "fp16", None))
    monkeypatch.setattr(D, "load", lambda *a, **k: d)
    monkeypatch.setattr(device_profile, "check", lambda torch: ["GB10"])
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: type("Words", (), dict(decode=lambda self, t, **k: " ".join(map(str, t))))())
    monkeypatch.setattr(mimir_session5, "seeds", lambda _: 4)
    monkeypatch.setattr(B, "SHORTEST_BLOCK", 0.)
    for name, value in dict(CALIBRATION=3, SKIP=1, SEEDED=3, LIMIT=LIMIT).items():
        monkeypatch.setattr(K, name, value)
    monkeypatch.setattr(G, "LIMIT", LIMIT)
    monkeypatch.setattr(B, "TRIAL", 4)
    monkeypatch.setattr(G.experiment, "__defaults__", (*G.experiment.__defaults__[:-1], 4))
    monkeypatch.setattr(G, "TOTAL", dict(A=6, B=6, C=6))
    return gold


def rows(root, name):
    return [json.loads(f.read_bytes()) for f in sorted((root/name).glob("*.json"))]


def test_all_parts_from_start_to_zip(machine, tmp_path):
    with pytest.raises(SystemExit):
        G.run(tmp_path, "C", "abc")         # needs part A
    for part in "ABC":
        G.run(tmp_path, part, "abc")
    ours = set(K.ARMS["G"])
    wanted = dict(G=ours | {K.TARGET, K.SUFFIX, K.RECYCLING}, H=ours | {K.TARGET, K.SUFFIX, K.RECYCLING, "dflash"}, N=set(K.ARMS["N"]))
    for name, arms in wanted.items():
        found = rows(tmp_path, name)
        assert len(found) == 6 and all(set(r["runs"]) == arms and not r["outputs"] and not r["drafts"] and all(x["tokens"] == machine[r["id"]] for x in r["runs"].values()) for r in found)
        assert len(rows(tmp_path, f"trial_{name}")) == 4
    packs = json.loads((tmp_path/"manifest.json").read_text())["packs"]
    assert {n: x["targets"] for n, x in packs.items()} == dict(G=K.TARGET, H=K.TARGET, N="G") and all("driver" in x["machine"] for x in packs.values())
    assert set(packs["G"]["costs"]) == {"nomem", "full", "bare", "noisy", "scored_noisy"} and packs["N"]["costs"] == {k: packs["G"]["costs"][k] for k in ("bare", "scored_noisy")}
    scores = json.loads((tmp_path/"scores.json").read_text())
    assert {"G", "H", "N", "seeds"} <= set(scores) and scores["seeds"]["verdicts"] == {} and all(v["same_output_as_target"] == 6 for n in "GHN" for v in scores[n]["result"]["table"].values())
    assert all(v["differ_from_log"] == 0 for n in "GHN" for v in scores[n]["result"]["guides"].values()) and "answers" not in scores["G"]
    with ZipFile(tmp_path/G.ARCHIVE) as z:
        assert {"scores.json", "report.md", "per_prompt.csv", "per_round.jsonl", "manifest.json", "costs_G.json", "seeds_N.json", "texts_G.json", "texts_N.json", "G/005.json", "H/005.json", "N/005.json", "trial_H/003.json"} <= set(z.namelist())
    assert G.status(tmp_path, list("ABC")) == 0
    before = (tmp_path/"N/005.json").read_bytes()
    G.run(tmp_path, "C", "abc")             # finished: nothing to do
    for name, part in (("H", "B"), ("N", "C")):         # stopped after five prompts: goes on from there
        whole = rows(tmp_path, name)
        (tmp_path/f"{name}/005.json").unlink(), (tmp_path/f"status_{name}.json").unlink()
        G.run(tmp_path, part, "abc")
        again = rows(tmp_path, name)
        assert [r["id"] for r in again] == [r["id"] for r in whole] and all(again[-1]["runs"][a]["tokens"] == x["tokens"] for a, x in whole[-1]["runs"].items())
        if name == "N":
            steady = [a for a, c in K.ARMS["N"].items() if c.costs]
            assert all([r["draft"] for r in again[-1]["runs"][a]["rounds"]] == [r["draft"] for r in whole[-1]["runs"][a]["rounds"]] for a in steady) and again[-1]["weights"] == whole[-1]["weights"] and again[-1]["handoff"] == whole[-1]["handoff"]
    assert json.loads(before)["id"] == again[-1]["id"]
    (tmp_path/"status_N.json").unlink()
    with pytest.raises(SystemExit):
        G.run(tmp_path, "C", "another")


def test_inputs_and_models(tmp_path, monkeypatch):
    for part, name in (("A", "G"), ("B", "H")):
        plain = G.workload(part)
        (tmp_path/f"{name}.json.gz").write_bytes(G.freeze(name))
        monkeypatch.setattr(G, "INPUTS", tmp_path)
        frozen = G.workload(part)
        monkeypatch.setattr(G, "INPUTS", ROOT/"inputs")
        assert len(plain[0]) == G.TOTAL[part] and len(plain[1]) >= K.CALIBRATION
        for a, b in zip(plain[:4], frozen[:4]):
            assert [list(x[2]) if len(x) == 3 and isinstance(x[0], str) else list(x) for x in a] == [list(x[2]) if len(x) == 3 and isinstance(x[0], str) else list(x) for x in b]
        assert [x[:2] for x in plain[0]] == [tuple(x[:2]) for x in frozen[0]] and plain[4:] == frozen[4:]
        assert len(frozen[3]) - len(frozen[2]) == (20 if part == "B" else 0)
    assert G.workload("C")[0] == G.workload("A")[0] and G.revisions("C") == G.revisions("A")
    assert set(G.revisions("B")) == {"meta-llama/Llama-3.2-1B-Instruct", "meta-llama/Llama-3.1-8B-Instruct", B.DFLASH_REPO} and set(G.revisions("A")) | set(G.revisions("B")) == set(B.SIZE_GB)


def test_the_launcher():
    text = (ROOT/"gb10/run_select.sh").read_text()
    assert subprocess.run(["bash", "-n", str(ROOT/"gb10/run_select.sh")]).returncode == 0 and "main.sh" not in text and "mimir_gb10_main.py" not in text and "echo ABC)" in text
    run = [sys.executable, str(ROOT/"scripts/mimir_gb10_select.py"), "status", "--parts", "AC", "--output"]
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        out = subprocess.run([*run, folder], capture_output=True, text=True, env=os.environ | dict(PYTHONPATH=f"{ROOT}/src:{ROOT}/scripts"))
    assert out.returncode == 0 and "Phần C, chính: 0/300 câu" in out.stdout and "Phần B" not in out.stdout
