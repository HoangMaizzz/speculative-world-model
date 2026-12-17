"""EAGLE-3 harness (task 5) on CPU with the official EAGLE code: a tiny random Llama target and a random EAGLE-3 head.

The head is random, so EAGLE-3 accepts little, but greedy verification must keep every output equal to the target's
greedy output, with and without the memory branch; and a memory that holds the target's own outputs must win rounds.
Needs the EAGLE environment (torch 2.6, transformers 4.53.1) and EAGLE_SRC pointing at a checkout of SafeAILab/EAGLE;
skipped otherwise. Run: EAGLE_SRC=/tmp/eagle_src/repo /tmp/eagle-venv/bin/python -m pytest tests/test_eagle3_t4.py
"""

import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
EAGLE_SRC = os.environ.get("EAGLE_SRC")
pytestmark = pytest.mark.skipif(not EAGLE_SRC or not Path(EAGLE_SRC, "eagle").is_dir(), reason="needs EAGLE_SRC")
V = 96
TARGET = "meta-llama/Llama-3.1-8B-Instruct"


def build_models(tmp):
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    sys.path.insert(0, EAGLE_SRC)
    from eagle.model.cnets import Model
    from eagle.model.configs import EConfig

    torch.manual_seed(0)
    base = tmp/"base"
    cfg = LlamaConfig(vocab_size=V, hidden_size=64, intermediate_size=128, num_hidden_layers=8, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=2048, eos_token_id=V - 1, bos_token_id=0,
                      tie_word_embeddings=False)
    LlamaForCausalLM(cfg).save_pretrained(base, safe_serialization=True)
    vocab = {f"t{i}": i for i in range(V - 2)} | {"<|eot_id|>": V - 2, "</s>": V - 1}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="t0"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="</s>", unk_token="t0").save_pretrained(base)
    head = tmp/"head"
    head.mkdir()
    hcfg = dict(vocab_size=V, draft_vocab_size=V, hidden_size=64, target_hidden_size=64, intermediate_size=128,
                num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                rms_norm_eps=1e-6, hidden_act="silu", pad_token_id=None, bos_token_id=0, eos_token_id=V - 1)
    (head/"config.json").write_text(json.dumps(hcfg))
    model = Model(EConfig.from_pretrained(head/"config.json"), load_emb=False)
    torch.save({k: v for k, v in model.state_dict().items() if k not in ("d2t", "t2d")}, head/"pytorch_model.bin")
    return base, head


def naive_outputs(base, head, prompts, max_new):
    import torch
    sys.path.insert(0, EAGLE_SRC)
    from eagle.model.ea_model import EaModel

    model = EaModel.from_pretrained(base_model_path=str(base), ea_model_path=str(head), use_eagle3=True,
                                    torch_dtype=torch.float32, total_token=60, depth=7, top_k=10).eval()
    with torch.inference_mode():
        return [model.naivegenerate(torch.tensor([p]), temperature=0., max_new_tokens=max_new, log=True,
                                    is_llama3=True)[0][0, len(p):].tolist() for p in prompts]


def test_eagle3_and_memory_branch_keep_greedy_outputs(tmp_path):
    base, head = build_models(tmp_path)
    prompts = [[1, 5, 9, 13, 5, 9, 13, 5, 9], [2, 7, 7, 3, 2, 7, 7, 3], [4, 4, 8, 15, 16, 23, 42 % V, 4, 8]]
    max_new = 40
    gold = naive_outputs(base, head, prompts, max_new)
    ids = [f"math500:{i}" for i in range(len(prompts))]
    manifest = dict(suite="eagle_ref", revision="r" * 40, models={TARGET: "x"}, max_new=max_new,
                    prompts=[dict(id=i, dataset="math500", prompt_tokens=p) for i, p in zip(ids, prompts)])
    archive = tmp_path/"full_eval_results.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("manifest.json", json.dumps(manifest))
        for k, (i, g) in enumerate(zip(ids, gold)):
            z.writestr(f"rows/{k:03d}.json", json.dumps(dict(prompt=i, runs=dict(target_ar=dict(tokens=g)))))
    # The memory corpus holds the target's own outputs, so retrieved chains are often right and must win rounds.
    records = [dict(id=f"gsm8k:{k}", dataset="gsm8k", role="memory", output_tokens=list(p) + g)
               for k, (p, g) in enumerate(zip(prompts, gold))] + [dict(id="gsm8k:99", dataset="gsm8k", role="seed",
                                                                       output_tokens=[1, 2, 3])]
    bundle = tmp_path/"memory_corpus.zip"
    with ZipFile(bundle, "w") as z:
        z.writestr("manifest.json", json.dumps(dict(protocol="memory-bundle-v2", finished=True, smoke=False,
                                                    prompts=[dict(id=r["id"]) for r in records],
                                                    seed_ids=["gsm8k:99"], eos=[V - 1], excluded_ids=[])))
        z.writestr("outputs.jsonl", "\n".join(json.dumps(r) for r in records))
    (Path(EAGLE_SRC)/"COMMIT").write_text("test\n")
    out = tmp_path/"out"
    cmd = [sys.executable, str(ROOT/"scripts/eagle3_t4.py"), "--eagle-src", EAGLE_SRC, "--prompts", str(archive),
           "--bundle", str(bundle), "--output", str(out), "--revision", "r" * 40, "--max-new", str(max_new),
           "--base", str(base), "--head", str(head)]
    subprocess.run(cmd, check=True, cwd=ROOT)
    result = json.loads((out/"eagle3_results.json").read_text())
    assert result["finished"] and result["completed"] == 3
    rows = [json.loads(line) for line in (out/"rows.jsonl").read_text().splitlines()]
    for row, g in zip(rows, gold):
        for arm in ("naive", "eagle3", "eagle3_mem"):
            assert row["runs"][arm]["tokens"][:max_new] == g[:max_new], (row["prompt"], arm)
        assert row["runs"]["eagle3"]["head_calls"] > 0 and row["runs"]["eagle3"]["mem_rounds"] == 0
    arms = result["summary"]["arms"]
    assert arms["eagle3_mem"]["mem_rounds"] > 0 and arms["eagle3_mem"]["mem_wins"] > 0
    assert arms["eagle3"]["exact_vs_naive"] == 3 and arms["eagle3_mem"]["exact_vs_eagle3"] == 3
    assert arms["eagle3_mem"]["exact_vs_our_target"] == 3
    assert set(result["summary"]["pairs"]) == {"naive_over_eagle3", "eagle3_over_eagle3_mem", "naive_over_eagle3_mem"}
    # Resume: a second run finds every prompt done and rebuilds the same summary.
    subprocess.run(cmd, check=True, cwd=ROOT)
    again = json.loads((out/"eagle3_results.json").read_text())
    assert again["summary"]["arms"]["naive"]["new_tokens"] == arms["naive"]["new_tokens"]
