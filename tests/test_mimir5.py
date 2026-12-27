"""MimirDraft sessions 5-8: published baselines beside the final method, their state across a pause, scoring, the EAGLE-3 hand-over."""
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"tests")]

import eagle3_tune as T  # noqa: E402
import kaggle_mimir as K  # noqa: E402
import mimir_engine as M  # noqa: E402
import mimir_score5 as S5  # noqa: E402
import mimir_session as X  # noqa: E402
import mimir_session5 as X5  # noqa: E402
from test_mimir import EOS, LIMIT, one_thread, setting  # noqa: E402,F401


@pytest.mark.parametrize("name,groups", [("math", {"math500", "gsm8k"}), ("code", {"humaneval", "mbpp"}), ("llama", {"math500", "gsm8k"}),
                                         ("holdout", {"math500", "gsm8k", "humaneval", "mbpp"})])
def test_workloads_are_those_of_the_earlier_sessions(name, groups):
    prompts, documents, eos, models = X5.workload(name)
    assert len({i for i, _, _ in prompts}) == S5.FULL[name] and {d for _, d, _ in prompts} == groups and len(documents) == (6032 if name == "holdout" else 3016) and eos
    assert any("Llama" in m for m in models) == (name == "llama")
    session, phase = dict(math=(1, "speed"), code=(2, "code"), llama=(2, "llama"), holdout=(3, "holdout"))[name]
    rows = S5.load(ROOT/f"experiments/mimir_session{session}/mimir_session{session}.zip", (phase,))[0][phase]
    assert [r["id"] for r in rows] == [i for i, _, _ in prompts]
    r = S5.Units(rows, name).pair("mimir64", "fixed32")[0]
    assert r[0] == pytest.approx(S5.EARLIER[name], abs=1.01e-3)
    assert len(X5.public_arms(name)) == (6 if name == "llama" else 7)


def test_every_baseline_is_lossless_and_resumes_to_the_same_state(setting, tmp_path, monkeypatch):  # noqa: F811
    import related_baselines as R
    q, p, prompts, gold, documents = setting
    monkeypatch.setattr(R, "RestProposer", partial(R.RestProposer, fallback=5))      # its real fallback token is outside this vocabulary
    monkeypatch.setattr(M, "SPEED", {k: replace(v, stop="") for k, v in M.SPEED.items()})     # no clock in any decision
    monkeypatch.setitem(S5.FULL, "math", 6)
    build = tmp_path/"build"

    def go(folder, left):
        return X5.experiment(tmp_path/folder, "math", prompts, documents[:26], EOS, q, p, LIMIT, left, build)
    with torch.inference_mode():
        (tmp_path/"whole").mkdir(), (tmp_path/"cut").mkdir()
        assert go("whole", lambda: 1e9)
        left = iter([1e9] * 4 + [0.] * 99)
        assert not go("cut", lambda: next(left))
        done = len(list((tmp_path/"cut/math").glob("*.json")))
        assert 0 < done < 6
        manifest = json.dumps(dict(setting="math", revision="r"))
        (tmp_path/"cut/manifest.json").write_text(manifest)
        X.pack(tmp_path/"cut", X5.archive("math"))
        assert K.find_resume(tmp_path/"cut", 5) == tmp_path/"cut/mimir_session5.zip"
        X.restore(tmp_path/"new", tmp_path/"cut/mimir_session5.zip", ("math", "state"))
        assert go("new", lambda: 1e9)
    (tmp_path/"whole/manifest.json").write_text(manifest)
    (name, one, _, eagle), (_, two, _, _) = S5.read(tmp_path/"whole"), S5.read(tmp_path/"new")
    assert name == "math" and eagle is None
    arms = {X.TARGET, "fixed32", "mimir64", *X5.PUBLIC}
    for a, b, (pid, _, _) in zip(one, two, prompts, strict=True):
        assert set(a["runs"]) == arms and all(r["tokens"] == gold[pid] for r in b["runs"].values())
        for arm in arms:
            assert {k: v for k, v in a["runs"][arm]["counts"].items() if not k.endswith("_ms")} == {k: v for k, v in b["runs"][arm]["counts"].items() if not k.endswith("_ms")}, arm
    assert (tmp_path/"whole/state/math_ouro.json").read_bytes() == (tmp_path/"new/state/math_ouro.json").read_bytes()
    accepted = {a: sum(r["runs"][a]["counts"].get("accepted", 0) for r in two) for a in S5.FREE}
    assert min(accepted.values()) > 0, accepted     # drafts of the drafter arms rarely match here: the two tiny models are unrelated
    s = S5.score(dict(math=(two, None)))
    assert set(s["checks"]["math"]) == set(S5.CHECKS) and s["checks"]["math"]["P151"] and s["verdicts"] == {}
    assert "Token Recycling" in S5.markdown(s)
    result = subprocess.run([sys.executable, str(ROOT/"scripts/mimir_score5.py"), str(tmp_path/"whole"), "--out", str(tmp_path/"scored")], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert len((tmp_path/"scored/per_prompt.csv").read_text().splitlines()) == 1 + 6 * 10


MS = {X.TARGET: 6300., "fixed32": 2120., "mimir64": 1960., "hf_pld": 4420., "hf_assisted": 4690., "token_recycling": 3300., "suffix_decoding": 3930.,
      "suffix_decoding+mem_all": 3430., "rest+mem_all": 4750., "ouro4_hist": 3620.}


def fake(name, ms, n=None):
    """`n` prompts of 100 tokens whose times are those of `ms`"""
    prompts, *_ = X5.workload(name)
    ms = {a: v for a, v in ms.items() if a in (X.TARGET, "fixed32", "mimir64", *X5.public_arms(name))}
    return [dict(id=i, dataset=d, outputs={}, drafts={}, order=list(ms), weights={},
                 runs={a: dict(tokens=[1] * 100, counts=dict(wall_ms=v * (1 + k % 7 / 50), prefill_ms=40., verify_ms=v * .9, draft_forwards=0, rounds=30)) for a, v in ms.items()})
            for k, (i, d, _) in enumerate(prompts[:n])]


def test_verdicts():
    times = dict(math=MS, llama=MS | {"fixed32": 2050.}, holdout=MS | {"suffix_decoding+mem_all": 3150.})
    sessions = {s: (fake(s, ms), None) for s, ms in times.items()}
    s = S5.score(sessions)
    assert s["verdicts"] == dict.fromkeys(S5.CHECKS, True)
    assert s["settings"]["holdout"]["strongest"] == "suffix_decoding+mem_all" and set(s["settings"]["holdout"]["ratios"]) == {"all", "math500", "gsm8k", "humaneval", "mbpp", "toán", "code"}
    assert s["settings"]["math"]["ratios"]["all"]["token_recycling"][0] == pytest.approx(3300/1960, abs=1e-3)
    assert s["settings"]["math"]["over_target"]["mimir64"][0] == pytest.approx(6300/1960, abs=1e-3)
    assert s["settings"]["math"]["free_drafting"]["token_recycling"][0] < s["settings"]["math"]["ratios"]["all"]["token_recycling"][0]
    assert S5.score({k: sessions[k] for k in ("math", "holdout")})["verdicts"] == {}
    assert S5.score({k: sessions[k] for k in S5.MAIN})["verdicts"] == dict.fromkeys(S5.CHECKS, True)
    slow = dict(sessions, llama=(fake("llama", times["llama"] | {"token_recycling": 2400.}), None))
    bad = S5.score(slow)
    assert not bad["verdicts"]["P147"] and "P147 (llama)" in bad["next"]
    wrong = fake("math", MS, 5)
    wrong[0]["outputs"] = dict(mimir64=dict(reference_minus_other=.5))
    assert S5.score(dict(math=(wrong, None)))["verdicts"] == dict(P151=False)


def test_eagle_reads_the_llama_session(tmp_path, monkeypatch):
    out, rows = tmp_path/"out", fake("llama", MS)
    (out/"llama").mkdir(parents=True)
    for i, r in enumerate(rows):
        (out/f"llama/{i:03d}.json").write_text(json.dumps(r))
    (out/"manifest.json").write_text(json.dumps(dict(setting="llama", revision="r", models=X5.workload("llama")[3])))
    X5.export_for_eagle(out, tmp_path/"hand")
    manifest, suite = T.read_suite(tmp_path/"hand")
    assert manifest["suite"] == "mimir_llama" and len(suite) == 200 and "meta-llama/Llama-3.1-8B-Instruct" in manifest["models"]
    from zipfile import ZipFile
    with ZipFile(ROOT/"experiments/eagle_tune/eagle_tune_results.zip") as z:        # the prompts that chose the tree are left out again
        old = json.loads(z.read("eagle_tune_results.json"))
    sweep = T.sweep_ids(manifest["prompts"])
    assert sweep == old["sweep_prompts"] and old["summary"]["best"] == T.key(X5.EAGLE_TREE)

    def arm(ms):
        return dict(wall_ms=ms, new_tokens=100, accepted=100, rounds=25, verify_ms=ms / 2, tokens=[0] * 100)
    final = [dict(prompt=p["id"], dataset=p["dataset"], runs=dict(naive=arm(6000.), eagle3=arm(2500.), eagle3_tuned=arm(2400.))) for p in manifest["prompts"]]
    result = dict(finished=True, summary=T.summarize(final, suite, sweep, X5.EAGLE_TREE, {}, X5.OURS))
    folder = out/"eagle/eagle3_tune_x"
    folder.mkdir(parents=True)
    (folder/"eagle_tune_results.json").write_text(json.dumps(result))
    X.pack(out, X5.archive("llama"))
    name, read, _, eagle = S5.read(out/X5.archive("llama"))
    s = S5.score({name: (read, eagle)})
    e = s["settings"]["llama"]["eagle3"]
    assert e["prompts"] == 160 and e["method"]["ratio"][0] == pytest.approx(6300 / 1960 / 2.5, rel=.02) and s["verdicts"] == dict(P145=True)
    assert "EAGLE-3" in S5.markdown(s)

    calls = []
    monkeypatch.setattr(K.subprocess, "run", lambda cmd, **k: calls.append(cmd) or type("R", (), dict(returncode=0)))
    assert K.eagle(ROOT, "a" * 40, out, 1.) == 3 and not calls
    assert K.eagle(ROOT, "a" * 40, out, 5.) == 0
    monkeypatch.undo()
    import kaggle_eagle3 as E
    seen = []
    monkeypatch.setattr(sys, "argv", calls[0][2:])
    monkeypatch.setattr(E.subprocess, "check_output", lambda *a, **k: "a" * 40)
    monkeypatch.setattr(E, "check_gpus", lambda: None)
    monkeypatch.setattr(E, "ensure_environment", lambda *a: tmp_path/"python")
    monkeypatch.setattr(E, "setup_command", lambda *a: None)
    monkeypatch.setattr(E, "run_streamed", lambda cmd, **k: seen.append(cmd) or 0)
    monkeypatch.setattr(E, "Path", lambda x: tmp_path/Path(x).name if str(x).startswith("/tmp/eagle3-") else Path(x))     # its fixed folders
    (tmp_path/"eagle3-venv").mkdir()
    E.main()
    command = list(map(str, seen[0]))
    assert command[-6:] == ["--method", "mimir64", "--tree", "16", "4", "6"] and "--bundle" not in command

    # the EAGLE script itself with a stand-in model: a given tree means no sweep, and MimirDraft is the arm it is compared with
    import eagle3_t4
    import huggingface_hub
    from types import ModuleType, SimpleNamespace
    model = SimpleNamespace(eval=lambda: None)
    for name in ("eagle", "eagle.model", "eagle.model.ea_model"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules["eagle.model"].ea_model = sys.modules["eagle.model.ea_model"]
    sys.modules["eagle.model.ea_model"].EaModel = SimpleNamespace(from_pretrained=lambda **k: model)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: "x")
    monkeypatch.setattr(eagle3_t4, "Probe", lambda *a: None)
    used = []

    def run_arm(model, probe, name, prompt, max_new, sync, torch, config=None):
        used.append((name, config))
        return arm(dict(naive=6000., eagle3=2500., eagle3_tuned=2400.)[name])
    monkeypatch.setattr(T, "run_arm", run_arm)
    monkeypatch.setattr(sys, "argv", ["eagle3_tune.py", *[str(tmp_path/"hand") if a.startswith("/tmp/eagle_prompts_") else a for a in command[3:]]])
    T.main()
    output = Path(command[command.index("--output") + 1])
    result = json.loads((output/"eagle_tune_results.json").read_text())
    assert result["finished"] and result["summary"]["groups"]["held_out_160"]["method_over_eagle3_tuned"]["ratio"][0] == pytest.approx(e["method"]["ratio"][0])
    assert set(used) == {("naive", None), ("eagle3", (60, 7, 10)), ("eagle3", (16, 4, 6)), ("eagle3_tuned", (16, 4, 6))}
