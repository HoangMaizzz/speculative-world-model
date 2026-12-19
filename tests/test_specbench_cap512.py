import ast
import csv
from collections import Counter
import json
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SB = ROOT/"specbench"
sys.path.insert(0, str(SB))
import cap_summary as CS  # noqa: E402
import fp32_summary as FS  # noqa: E402
import make_cap512_schedule as MS  # noqa: E402


def test_schedule_is_mt_only_balanced_and_matches_file():
    rows = list(csv.DictReader((SB/"schedule_cap512.csv").open(encoding="utf-8")))
    assert len(rows) == 160 and {r["group"] for r in rows} == {"mt"}
    assert {(int(r["question_id"]), int(r["turn"])) for r in rows} == {(i, t) for i in range(81, 161) for t in (1, 2)}
    for turn in ("1", "2"):
        orders = [[r[f"arm{i}"] for i in range(1, 7)] for r in rows if r["turn"] == turn]
        assert all(sorted(o) == sorted(MS.ARMS6) for o in orders)
        for pos in zip(*orders):
            assert set(Counter(pos).values()) <= {13, 14}
    rebuilt = MS.build()
    assert [(r["question_id"], r["turn"], r["arm1"]) for r in rebuilt] == \
           [(int(r["question_id"]), int(r["turn"]), r["arm1"]) for r in rows]
    # Williams: each ordered pair adjacent once per block of six sequences
    seqs = MS.williams(6)
    assert Counter(p for s in seqs for p in zip(s, s[1:])) == Counter({(a, b): 1 for a in range(6) for b in range(6) if a != b})


def test_runner_uses_the_cap_and_arm_options_everywhere():
    src = (SB/"run_specbench.py").read_text()
    tree = ast.parse(src)
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    names = {n.id for n in ast.walk(main) if isinstance(n, ast.Name)}
    assert "LIMIT" not in names and "limit" in names
    body = ast.get_source_segment(src, main)
    assert "range(1,9)" not in body and "measure(warm,1,arms" in body and "for planned in plan()" in body
    for flag in ("--limit", "--arms", "--schedule", "--skip-pilot", "--protocol-suffix", "--checkpoint-name"):
        assert flag in src


def test_load_schedule_rejects_bad_rows(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("rs", SB/"run_specbench.py")
    src = (SB/"run_specbench.py").read_text()
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "load_schedule")
    ns = {"Path": Path}
    exec(compile(ast.Module([fn], []), "load_schedule", "exec"), ns)
    rows = ns["load_schedule"](SB/"schedule_cap512.csv", MS.ARMS6)
    assert len(rows) == 160
    bad = tmp_path/"bad.csv"
    text = (SB/"schedule_cap512.csv").read_text().splitlines()
    text[1] = text[1].rsplit(",", 1)[0] + ",AR"
    bad.write_text("\n".join(text))
    try:
        ns["load_schedule"](bad, MS.ARMS6)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def fake_row(qid, turn, limit):
    runs, match = {}, {}
    for arm, ms in (("AR", 60.), ("TR", 42.), ("PLD", 50.), ("SD", 50.), ("A11", 35.), ("A01", 38.)):
        n = limit if (arm == "AR" and qid % 2) else 100
        runs[arm] = dict(tokens=[1] * n, counts=dict(wall_ms=ms * n, draft_forwards=50 if arm == "A11" else 60))
        match[arm] = dict(exact=True)
    return dict(question_id=qid, turn=turn, group="mt", runs=runs, match=match)


def test_cap_summary_on_synthetic_checkpoint(tmp_path):
    rows = [fake_row(q, t, 512) for q in range(81, 91) for t in (1, 2)]
    z = tmp_path/"c.zip"
    with ZipFile(z, "w") as f:
        for r in rows:
            f.writestr(f"rows/{r['question_id']}_{r['turn']}.json", json.dumps(r))
    m = CS.metrics(CS.load_rows(z), sorted(rows[0]["runs"]), 512, reps=200)
    assert m["rows"] == 20 and m["dialogues"] == 10 and m["cap_hits"]["AR"] == 10
    assert abs(m["ms_per_token"]["A11"] - 35.) < 1e-9 and abs(m["a11_vs"]["TR"][0] - 1.2) < 1e-9
    assert abs(m["prompt_index_q_reduction_pct"][0] - 100 * (1 - 50 / 60)) < 1e-9


def test_fp32_cases_and_summary():
    cases = json.loads((ROOT/"experiments/specbench/fp32_cases.json").read_text())
    assert len(cases) == 101 and sum("A11" in c["seen_in"] for c in cases) == 33
    assert all(c["family"] == "qwen" and c["target_token"] != c["arm_token"] for c in cases)
    rows = [dict(prompt=c["prompt"], k=c["k"], target_token=c["target_token"], arm_token=c["arm_token"],
                 fp32_gap_target_minus_arm=0.01, fp32_top1_minus_top2=0.01, fp32_argmax_is="target") for c in cases]
    s = FS.summarize(cases, rows)
    assert s["all"]["n"] == 101 and s["a11"]["n"] == 33 and s["all"]["top2_is_the_pair"] == 101


def test_cell_arguments_parse_with_the_runner_parser():
    """The 19/12 cell failed with exit 2: argparse read '-cap512' as a flag. Parse the exact arguments of the cell."""
    import re
    sys.path.insert(0, str(SB))
    import run_specbench as RS
    cell = (ROOT/"kaggle/cell_specbench_cap512.py").read_text()
    block = cell[cell.index('cmd = [python'):cell.index('if prior:')]
    literals = re.findall(r'"(--[^"]+|[A-Z0-9,]+|512)"', block)
    argv = ["--output", "out"]
    for item in literals:
        if item in ("--output",):
            continue
        argv.append(item)
        if item in ("--schedule", "--checkpoint-name", "--deadline"):
            argv.append({"--schedule": "s.csv", "--checkpoint-name": "c.zip", "--deadline": "1e10"}[item])
    a = RS.build_parser().parse_args(argv)
    assert a.limit == 512 and a.arms == "AR,TR,PLD,SD,A11,A01" and a.protocol_suffix == "-cap512" and a.skip_pilot
    try:
        RS.build_parser().parse_args(["--output", "o", "--protocol-suffix", "-cap512"])
    except SystemExit as e:
        assert e.code == 2
    else:
        raise AssertionError("spaced dash value should fail, which is why the cell uses '=' form")
