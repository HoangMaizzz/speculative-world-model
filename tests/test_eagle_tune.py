import json
import sys
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
import eagle3_tune as T  # noqa: E402
import kaggle_pipeline as K  # noqa: E402


class Layer:
    def __init__(self):
        self.total_tokens, self.depth, self.top_k, self.inits = 59, 7, 10, 0

    def init_tree(self):
        self.inits += 1


def suite(n=10):
    prompts = [dict(id=f"{'math500' if i % 2 else 'gsm8k'}:{i}", dataset="math500" if i % 2 else "gsm8k",
                    prompt_tokens=[1, 2, i]) for i in range(n)]
    rows = [dict(prompt=p["id"], runs={"target_ar": dict(tokens=[0] * 100, counts=dict(wall_ms=6000.)),
                                       "fixed2_stop+mem_all": dict(tokens=[0] * 100, counts=dict(wall_ms=2000.))})
            for p in prompts]
    return dict(suite="eagle_ref", prompts=prompts, revision="abc", models={}), rows


def arm(wall, tokens=100, accepted=100, rounds=20, verify=0.):
    return dict(wall_ms=wall, new_tokens=tokens, accepted=accepted, rounds=rounds, verify_ms=verify, tokens=[0] * tokens)


def test_set_tree_and_choose():
    model = SimpleNamespace(ea_layer=Layer())
    T.set_tree(model, (32, 6, 8))
    assert (model.ea_layer.total_tokens, model.ea_layer.depth, model.ea_layer.top_k, model.ea_layer.inits) == (31, 6, 8, 1)
    rows = [dict(runs={T.key(c): arm(2000. + 10 * c[0] if c != (24, 5, 8) else 1000.) for c in T.CONFIGS})]
    best, cost = T.choose(rows)
    assert best == (24, 5, 8) and set(cost) == {T.key(c) for c in T.CONFIGS}
    tie = [dict(runs={T.key(c): arm(1000.) for c in T.CONFIGS})]
    assert T.choose(tie)[0][0] == 16          # ties go to the smaller tree


def test_sweep_is_every_fifth_prompt_and_rotation_covers_all():
    manifest, _ = suite(200)
    ids = T.sweep_ids(manifest["prompts"])
    assert len(ids) == 40 and ids[1] == manifest["prompts"][5]["id"]
    assert sorted(T.rotated(T.CONFIGS, 3)) == sorted(T.CONFIGS)
    assert len({tuple(T.rotated(T.CONFIGS, i))[0] for i in range(7)}) == 7


def test_summarize_ratios():
    manifest, suite_rows = suite(10)
    rows = [dict(prompt=p["id"], dataset=p["dataset"],
                 runs=dict(naive=arm(6000.), eagle3=arm(2400., verify=1500.), eagle3_tuned=arm(2000., verify=1000.)))
            for p in manifest["prompts"]]
    s = T.summarize(rows, suite_rows, T.sweep_ids(manifest["prompts"]), (32, 6, 8), {"T32-D6-K8": 20.})
    g = s["groups"]["held_out_160"]
    assert g["n"] == 8 and abs(g["eagle3_vs_naive"][0] - 2.5) < 1e-9 and abs(g["eagle3_tuned_vs_naive"][0] - 3.) < 1e-9
    assert abs(g["method_over_eagle3_tuned"]["ratio"][0] - 1.) < 1e-9          # method 3x, tuned EAGLE 3x
    assert abs(g["tuned_vs_default"][0] - 1.2) < 1e-9 and g["tuned_matches_naive"] == 8


def test_read_suite_zip_and_folder_and_pipeline_lookup(tmp_path):
    manifest, rows = suite(4)
    zpath = tmp_path/"in"/"full_eval_results_200_eagle.zip"
    zpath.parent.mkdir()
    with ZipFile(zpath, "w") as z:
        z.writestr("manifest.json", json.dumps(manifest))
        z.writestr("summary.json", json.dumps(dict(finished=True)))
        for i, r in enumerate(rows):
            z.writestr(f"rows/{i:03d}.json", json.dumps(r))
    m, r = T.read_suite(zpath)
    assert m["suite"] == "eagle_ref" and len(r) == 4
    folder = tmp_path/"unpacked"/"x"
    (folder/"rows").mkdir(parents=True)
    (folder/"manifest.json").write_text(json.dumps(manifest))
    (folder/"summary.json").write_text(json.dumps(dict(finished=True)))
    for i, row in enumerate(rows):
        (folder/"rows"/f"{i:03d}.json").write_text(json.dumps(row))
    assert len(T.read_suite(tmp_path/"unpacked")[1]) == 4
    assert K.find_suite_results([tmp_path/"in"], "eagle_ref") == zpath
    assert K.find_suite_results([tmp_path/"unpacked"], "eagle_ref") == folder
    assert K.find_suite_results([tmp_path/"in"], "table_qwen") is None
    args = SimpleNamespace(hours=5., started=K.perf_counter(), bundles=str(tmp_path/"in"), input=str(tmp_path/"in"),
                           revision="f" * 40)
    cmd = K.command_for("eagle_tune", args, tmp_path/"out", None, ROOT/"scripts")
    assert "--script" in cmd and "eagle3_tune.py" in cmd and str(zpath) in cmd and "--bundle" not in cmd
    assert K.expand("ET") == ["eagle_tune"] and "eagle_tune" in K.GATED
