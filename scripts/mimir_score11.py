"""Score Kaggle sessions 14 to 21 (mimir_packs.py) and the GB10 run of scenarios 10 and 12 (mimir_gb10_select.py).  usage: mimir_score11.py RESULTS --out DIR

RESULTS: the zip or folder of a session; every package in it is scored by itself, and arms are compared only within a package.
Speed ratio a / b = total ms per output token of b over that of a, everything included; 95% intervals: paired bootstrap over prompts,
stratified by dataset, 10,000 draws. Files: scores.json, report.md, per_prompt.csv, per_round.jsonl (arms with selection: draft, policy drawn,
p, V, and E = calls without a tree where the draw is on time). Package D adds quality.csv and divergence.csv (mimir_quality.py): the
programs that the models wrote run here, each in a process of its own. Packages N and G count right answers for every arm the same way.
Package N also reads which policy was the guide of each round, and recomputes it from V alone; in per_round.jsonl: guide, ybar (tokens per call
of each policy) and rate (kappa) as the round began, nodes (what the target checked beside the draft) and from_nodes (tokens accepted from them).

Packages P and U (scenario 13): arms that draw on time add up c_k V_k with the c_k of the manifest, and their bound is in ms too. For those arms
`time` gives the bound and the expected excess as a share of the best policy's draft time, and how often the drawn policy reads the store alone.

Package O (O1-O3) is pooled over its three repetitions: ratio over the 100 prompts, a prompt being the unit, and its spread between repetitions.
Package E has no timed arm: probes_E_*.json. Package T: the unit is a question, groups are the six tasks. An arm with `always` draws nothing:
no bound applies to it, and its table row says what its one policy needed.

Checks before any speed is read: the draw follows its formula and what it adds up stays within the bound of the best policy; arms with one
guide write the same drafts and need the same target calls; output equal to the target's up to near ties. Verdicts need every prompt."""

import argparse
import csv
import json
from pathlib import Path
import sys
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

import numpy as np

import mimir_packs
from dflash_baseline import ARM as DFLASH
from mimir_packs import AGAIN, LIMITS, ORDERS, REPEATED, SUFFIX, known_targets
from mimir_score import TARGET, export, interval, largest_gap, load, table
from mimir_score3 import Units, ci
from mimir_score9 import same_drafts
from mimir_selection import bound, certain, leader, losses, probabilities, widest
from mimir_session import RECYCLING

ARMS = {k: v for k, v in mimir_packs.ARMS.items() if k not in "ROE"} | dict.fromkeys(ORDERS, mimir_packs.ARMS["R"]) | {o: mimir_packs.arms(o) for o in AGAIN}
SAME = {k: v for k, v in mimir_packs.SAME.items() if k not in "ROE"} | dict.fromkeys(ORDERS, mimir_packs.SAME["R"]) | dict.fromkeys(AGAIN, mimir_packs.SAME["O"])
FULL = dict(A=300, L=200, B=300, C=300, M=300, D=300, N=300, G=300, H=200, P=300, U=300, V=300, Q=300, T=560, I=300, J=200) | dict.fromkeys((*ORDERS, *AGAIN), REPEATED)
TITLES = dict(A="Gói A: thêm bộ nhớ vào bộ giải mã đang thiếu nó", L="Kịch bản 10 trên T4: Llama, 200 câu toán", B="Gói B: giá của bảo đảm", C="Gói C: bộ nhớ có hại", M="Gói A2: kho tốt đến cùng nguồn xấu", D="Gói D: output tới 1.024 token",
              N="Kịch bản 12: tham chiếu thay đổi và bộ nhớ ở target", P="Kịch bản 13, gói A: 32 tập con nguồn", U="Kịch bản 13, gói B: các ô còn thiếu của bảng thêm nguồn", G="Kịch bản 10 trên GB10, phần A: Qwen, 300 câu holdout", H="Kịch bản 10 trên GB10, phần B: Llama, 200 câu toán",
              V="Kịch bản 13, gói A bổ sung: cùng tham chiếu P1", Q="Kịch bản 13, gói A bổ sung: decoder đã có kho, chỉ thêm 4 nguồn nhiễu", T="Kịch bản 13, gói D: Spec-Bench, 480 câu",
              I="Kịch bản 13, gói C: bảng chính, Qwen, 300 câu holdout", J="Kịch bản 13, gói C: bảng chính, Llama, 200 câu toán", **{o: f"P1, P3, P10, P11 lặp lại, thứ tự câu {k} và seed {k}, 100 câu" for k, o in enumerate(AGAIN, 1)},
              **{o: f"M5 lặp lại, thứ tự câu {k + 1}" for k, o in enumerate(ORDERS)})
REAL = ("output của model khác", "mã cũ", "định dạng khác")
LAST = {"tuned_cost32": "Cố định tinh chỉnh, luật chi phí, 32 nút ở target", "moving32": "**MimirDraft**, tham chiếu thay đổi, 32 nút ở target (N9)", "moving32_bare": "như trên, bỏ kho và output các câu trước"}
NAMES = dict(
    N={"N1": "Tinh chỉnh tay, bỏ kho", "N2": "+ kho và 4 nguồn nhiễu, learned weights + điểm cố định", "N3": "+ kho và 4 nguồn nhiễu, **MimirDraft**, tham chiếu N1", "N4": "+ kho và 4 nguồn nhiễu, **MimirDraft**, tham chiếu thay đổi",
       "N5": "như N2, 32 nút ở target", "N6": "như N3, 32 nút ở target", "N7": "như N4, 32 nút ở target", "N8": "chỉ kho, **MimirDraft**, tham chiếu tinh chỉnh tay, 32 nút", "N9": "chỉ kho, **MimirDraft**, tham chiếu thay đổi, 32 nút",
       "N10": "N1 với 32 nút ở target (thêm ngoài kịch bản)"},
    A={"A1": "Drafter không bộ nhớ", "A2": "+ bộ nhớ hữu ích, tinh chỉnh tay chạy một mình", "A3": "+ bộ nhớ hữu ích, **MimirDraft**",
       "A4": "+ chỉ 4 nguồn vô ích, tinh chỉnh tay chạy một mình", "A5": "+ chỉ 4 nguồn vô ích, **MimirDraft**", "A6": "Tinh chỉnh tay, bỏ kho và output các câu trước",
       "A7": "+ kho và output các câu trước, chạy một mình", "A8": "+ kho và output các câu trước, **MimirDraft**", "A9": "+ 4 nguồn vô ích, chạy một mình", "A10": "+ 4 nguồn vô ích, **MimirDraft**"},
    L={TARGET: "Target một mình", SUFFIX: "SuffixDecoding + cùng kho", RECYCLING: "Token Recycling", "nomem": "Cùng drafter, không bộ nhớ", "tuned_cost": "Cố định tinh chỉnh, luật chi phí",
       "select": "**MimirDraft**", "select_bare": "**MimirDraft**, bỏ kho và output các câu trước", "tuned_noisy": "Cố định tinh chỉnh, thêm 4 nguồn vô ích", "select_noisy": "**MimirDraft**, thêm 4 nguồn vô ích"},
    B={"B1": "Chi phí đo khi chạy, hedge trong cây (như cũ)", "B2": "Như B1, thêm bộ nhớ ở target", "B3": "Chi phí đo khi chạy, hedge đọc từ chuỗi", "B4": "Hằng số, hedge trong cây",
       "B5": "Hằng số, hedge đọc từ chuỗi", "B6": "κ theo văn bản, hedge đọc từ chuỗi", "B7": "Như B6, thêm bộ nhớ ở target", "B8": "Learned weights + 4 nguồn vô ích, luật như B1",
       "B9": "Learned weights + điểm cố định, luật như B5", "B10": "**MimirDraft**, luật như B6", "B11": "**MimirDraft**, luật như B7"},
    C={"C0": "Tinh chỉnh tay, kho thường", "C1": "Tinh chỉnh tay + 4 nguồn vô ích", "C2": "**MimirDraft**, tham chiếu là C1",
       **{f"C{3+k}": f"Tinh chỉnh tay + {x}" for k, x in enumerate(REAL)}, **{f"C{6+k}": f"**MimirDraft** + {x}" for k, x in enumerate(REAL)}},
    M={"M1": "Tinh chỉnh tay, bỏ kho", "M2": "+ kho và 4 nguồn nhiễu, tinh chỉnh tay dùng hết", "M3": "+ kho và 4 nguồn nhiễu, bật/tắt", "M4": "+ kho và 4 nguồn nhiễu, learned weights + điểm cố định",
       "M5": "+ kho và 4 nguồn nhiễu, **MimirDraft**", "M6": "+ kho và 4 nguồn thật không liên quan, bật/tắt", "M7": "+ kho và 4 nguồn thật không liên quan, **MimirDraft**", "M8": "không nguồn mới, **MimirDraft**"},
    D={TARGET: "Target một mình", "select": "**MimirDraft** (cấu hình phiên 12)"},
    **dict.fromkeys(ORDERS, {f"S{k}": f"M5, seed {k}" for k in (1, 2, 3)}))
_, _both, _real = "**MimirDraft**", "+ kho và 4 nguồn nhiễu", "+ kho và 4 nguồn thật không liên quan"
NAMES |= dict(P={"P1": "Tinh chỉnh tay, không nguồn mới", "P2": f"{_both}, learned weights + điểm cố định", "P3": f"{_both}, {_}, sáu chính sách, tham chiếu P1", "P4": f"{_both}, {_}, 32 tập con, tham chiếu P1",
                 "P5": f"{_both}, {_}, 32 tập con, tham chiếu thay đổi", "P6": "như P1, 32 nút ở target", "P7": "như P2, 32 nút ở target", "P8": "như P4, 32 nút ở target", "P9": "như P5, 32 nút ở target",
                 "P10": "+ chỉ kho, learned weights + điểm cố định (thêm ngoài kịch bản)"},
              U={"U0": "Tinh chỉnh tay, không nguồn mới", "U1": f"{_real}, tinh chỉnh tay dùng hết", "U2": f"{_real}, learned weights + điểm cố định", "U3": f"{_real}, {_} (như M7)", "U4": f"{_real}, {_}, tham chiếu thay đổi",
                 "U5": f"{_real}, {_}, 32 tập con", "U6": "+ chỉ kho, learned weights + điểm cố định", "U7": "+ chỉ kho, tất cả hoặc không", "U8": "+ chỉ 4 nguồn nhiễu, learned weights + điểm cố định", "U9": "+ chỉ 4 nguồn nhiễu, tất cả hoặc không"})
NAMES |= dict(V={a: NAMES["P"][a] for a in ("P1", "P3", "P4")} | {"P10": f"{_both}, luôn dùng learned weights + điểm cố định, tham chiếu P1", "P11": f"{_both}, {_}, chọn giữa P1 và chính sách của P10, tham chiếu P1"},
              Q={"Q1": "Tinh chỉnh tay, có kho", "Q2": "+ 4 nguồn nhiễu, luôn dùng learned weights + điểm cố định, tham chiếu Q1", "Q3": f"+ 4 nguồn nhiễu, {_}, chọn giữa Q1 và chính sách của Q2", "Q4": f"+ 4 nguồn nhiễu, {_}, 16 tập con, tham chiếu Q1",
                 "Q5": "như Q2, chạy một mình"},
              T={TARGET: "Target một mình", RECYCLING: "Token Recycling", "T1": "Tinh chỉnh tay, không kho", "T2": "Tinh chỉnh tay, có kho", "T3": "Learned weights + điểm cố định, có kho, chạy một mình", "T4": f"{_}, tham chiếu T1",
                 "T5": f"{_}, tham chiếu thay đổi (thêm ngoài kịch bản)"},
              **dict.fromkeys("IJ", {TARGET: "Target một mình", RECYCLING: "Token Recycling", SUFFIX: "SuffixDecoding + cùng kho", "select": f"{_}, tham chiếu cố định", "select_noisy": f"{_}, tham chiếu cố định, thêm 4 nguồn nhiễu",
                                     "moving": f"{_}, tham chiếu thay đổi (thêm ngoài kịch bản)", "moving_noisy": f"{_}, tham chiếu thay đổi, thêm 4 nguồn nhiễu (thêm ngoài kịch bản)", "tuned": "Tinh chỉnh tay, cùng luật với MimirDraft",
                                     "tuned_noisy": "Tinh chỉnh tay, cùng luật, thêm 4 nguồn nhiễu", "tuned_cost": "Tinh chỉnh tay, luật chi phí đo", "learned_cost": "Learned weights + điểm cố định, luật chi phí đo",
                                     "learned": "Learned weights + điểm cố định, cùng luật với MimirDraft"}))
NAMES |= dict.fromkeys(AGAIN, {a: NAMES["V"][a] for a in ("P1", "P3", "P10", "P11")})
NAMES |= dict(G=NAMES["L"] | LAST, H=NAMES["L"] | {DFLASH: "DFlash"} | LAST)
PAIRS = dict(
    N=(*((f"N{k}", "N1") for k in range(2, 11)), ("N4", "N3"), ("N4", "N2"), ("N7", "N6"), ("N7", "N5"), ("N9", "N8"), ("N5", "N2"), ("N6", "N3"), ("N7", "N4"), ("N6", "N10"), ("N7", "N10")),
    A=(("A2", "A1"), ("A3", "A1"), ("A4", "A1"), ("A5", "A1"), ("A7", "A6"), ("A8", "A6"), ("A9", "A6"), ("A10", "A6"), ("A2", "A3"), ("A5", "A4"), ("A10", "A9"), ("A7", "A2")),
    L=(("select", TARGET), ("select", SUFFIX), ("select", RECYCLING), ("select", "nomem"), ("select", "tuned_cost"), ("select", "select_bare"), ("select_bare", SUFFIX), ("select_bare", RECYCLING),
       ("select_noisy", "tuned_noisy"), ("select_noisy", "select"), ("nomem", TARGET)),
    B=(("B2", "B1"), ("B3", "B1"), ("B4", "B1"), ("B5", "B1"), ("B6", "B5"), ("B7", "B5"), ("B7", "B6"), ("B7", "B2"), ("B8", "B1"), ("B9", "B5"), ("B10", "B6"), ("B11", "B7"), ("B11", "B10"), ("B11", "B5"), ("B11", "B1")),
    C=(("C1", "C0"), ("C2", "C1"), ("C2", "C0"), *((f"C{3+k}", "C0") for k in range(3)), *((f"C{6+k}", f"C{3+k}") for k in range(3)), *((f"C{6+k}", "C0") for k in range(3))),
    M=(*((f"M{k}", "M1") for k in range(2, 9)), ("M5", "M2"), ("M5", "M3"), ("M5", "M4"), ("M7", "M6"), ("M7", "M5")),
    D=(("select", TARGET),),
    **dict.fromkeys(ORDERS, (("S2", "S1"), ("S3", "S1"))))


PAIRS["G"] = (*PAIRS["L"], ("tuned_cost32", "tuned_cost"), ("moving32", TARGET), ("moving32", SUFFIX), ("moving32", RECYCLING), ("moving32", "select"), ("moving32", "tuned_cost32"), ("moving32_bare", SUFFIX),
              ("moving32_bare", RECYCLING), ("moving32_bare", "select_bare"))
PAIRS["H"] = (*PAIRS["G"], ("select", DFLASH), ("select_bare", DFLASH), ("moving32", DFLASH), ("moving32_bare", DFLASH))
PAIRS["P"] = (*((f"P{k}", "P1") for k in range(2, 11)), ("P4", "P3"), ("P5", "P2"), ("P5", "P4"), ("P10", "P2"), ("P5", "P10"), ("P8", "P6"), ("P9", "P7"), ("P9", "P8"), ("P7", "P2"), ("P8", "P4"), ("P9", "P5"))
PAIRS["U"] = (*((f"U{k}", "U0") for k in range(1, 10)), ("U3", "U1"), ("U3", "U2"), ("U4", "U2"), ("U4", "U3"), ("U5", "U3"), ("U5", "U2"), ("U7", "U6"), ("U9", "U8"))
PAIRS["V"] = (("P3", "P1"), ("P4", "P1"), ("P10", "P1"), ("P11", "P1"), ("P3", "P10"), ("P4", "P10"), ("P11", "P10"), ("P4", "P3"), ("P3", "P11"), ("P4", "P11"))
PAIRS["Q"] = (*((f"Q{k}", "Q1") for k in range(2, 6)), ("Q3", "Q2"), ("Q4", "Q2"), ("Q4", "Q3"), ("Q3", "Q5"), ("Q4", "Q5"), ("Q5", "Q2"))
PAIRS |= dict.fromkeys(AGAIN, (("P3", "P1"), ("P10", "P1"), ("P11", "P1"), ("P3", "P10"), ("P11", "P10")))
PAIRS["T"] = (*((f"T{k}", "T1") for k in range(2, 6)), ("T4", "T2"), ("T4", "T3"), ("T5", "T2"), ("T5", "T3"), ("T5", "T4"), ("T3", "T2"), *((a, b) for a in ("T1", "T2", "T3", "T4", "T5") for b in (TARGET, RECYCLING)))
PAIRS["I"] = PAIRS["J"] = (*((a, b) for a in ("select", "moving", "tuned", "learned") for b in (TARGET, SUFFIX, RECYCLING)), ("select", "tuned"), ("moving", "tuned"), ("select", "learned"), ("moving", "learned"), ("moving", "select"),
                           ("select_noisy", "tuned_noisy"), ("moving_noisy", "tuned_noisy"), ("select_noisy", "select"), ("moving_noisy", "moving"), ("tuned_noisy", "tuned"), ("moving_noisy", "select_noisy"),
                           ("tuned", "tuned_cost"), ("learned", "learned_cost"), ("select", "tuned_cost"), ("moving", "tuned_cost"), ("select", "learned_cost"), ("moving", "learned_cost"), ("learned", "tuned"))
RIVALS = dict(G=(SUFFIX, RECYCLING), H=(SUFFIX, RECYCLING, DFLASH))


def key(a, b):
    return f"{a} / {b}"


def priced(cfg, prices):
    """ms of a drafter call of every policy of an arm that draws on time, else ()"""
    return tuple(prices["fitted"][mimir_packs.shape(p)] for p in cfg.policies) if cfg.prices else ()


def guides(rows, arm, cfg, c=()):
    """who was the guide of each round, and whether that follows from the V of the earlier rounds (and the fixed guide stayed)"""
    names, totals, seen, last, changes, final, wrong, at = list(cfg.policies), [0] * len(cfg.policies), [0] * len(cfg.policies), None, 0, 0, 0, 0
    for r in rows:
        for x in r["runs"][arm]["rounds"]:
            wrong += x["guide"] != (leader(totals) if cfg.moving else names.index(cfg.guide))
            if last not in (None, x["guide"]):
                changes, final = changes + 1, at
            last, at = x["guide"], at + 1
            seen[last] += 1
            totals = [a + b for a, b in zip(totals, losses(x["V"], None, prices=c))]
    return dict(rounds=dict(zip(names, seen)), share={n: round(s / at, 4) for n, s in zip(names, seen)}, changes=changes, last_change=final, differ_from_log=wrong)


def nodes(rows, arm):
    """what the target checked beside the draft, and what it took from there"""
    rounds = [x for r in rows for x in r["runs"][arm]["rounds"]]
    return dict(per_round=round(sum(x["nodes"] for x in rounds) / len(rounds), 2), tokens_accepted_per_100=round(100 * sum(x["accepted"] - x["main_accepted"] for x in rounds) / sum(len(r["runs"][arm]["tokens"]) for r in rows), 2))


def deviation(units, a, b):
    """the speed ratio over the bootstrap draws: mean and standard deviation"""
    x = {(arm, f): units.total(arm, f) for arm in (a, b) for f in ("wall_ms", "tokens")}
    ratio = (units.w @ x[b, "wall_ms"]) / (units.w @ x[b, "tokens"]) / ((units.w @ x[a, "wall_ms"]) / (units.w @ x[a, "tokens"]))
    return [round(float(ratio.mean()), 4), round(float(ratio.std(ddof=1)), 4)]


def draw(rows, arm, cfg, c=()):
    """the draw of one arm, recomputed from its log"""
    names, reach, store_only = list(cfg.policies), widest(cfg.call_ms, c), 0.
    fixed = names.index(cfg.always) if cfg.always else None
    clean = names.index(next(x for x in (mimir_packs.learned(True), mimir_packs.FULL) if x in names)) if c else None     # reads the store and none of the four others
    totals, spread, mean, paid, calls, drawn, ms, wrong = [0.] * len(names), 0., 0., 0., [0] * len(names), [0] * len(names), [0., 0., 0.], 0
    for r in rows:
        for x in r["runs"][arm]["rounds"]:
            p, loss = probabilities(totals, spread, reach) if fixed is None else certain(len(names), fixed), losses(x["V"], x.get("E", [0] * len(names)), cfg.call_ms, c)
            store_only += p[clean] if c else 0
            wrong += max(abs(a - b) for a, b in zip(p, x["p"], strict=True)) > 2e-6
            mean, paid = mean + sum(a * b for a, b in zip(p, loss)), paid + loss[x["policy"]]
            calls, drawn[x["policy"]] = [c + v for c, v in zip(calls, x["V"])], drawn[x["policy"]] + 1
            ms = [ms[0] + x["replay_ms"], ms[1] + x["wait_ms"], max(ms[2], x["wait_ms"])]
            totals, spread = [c + v for c, v in zip(totals, loss)], spread + (max(loss) - min(loss)) ** 2
    best, n, limit = min(totals), sum(drawn), bound(len(names), spread, reach)
    out = dict(policies=names, guide=cfg.guide, rounds=n, calls=dict(zip(names, calls)), best=names[totals.index(best)], above_best_pct=dict(made=round(100 * (paid / best - 1), 3), expected=round(100 * (mean / best - 1), 3)),
                expected_calls=round(mean, 1), best_calls=round(best, 1), bound_calls=round(best + limit, 1),
                bound_pct=round(100 * limit / best, 3), within_bound=mean - best <= limit * (1 + 1e-9), probabilities_differ=wrong, drawn_share={k: round(d / n, 4) for k, d in zip(names, drawn)},
                replay_ms=round(ms[0] / n, 3), wait_ms=round(ms[1] / n, 4), longest_wait_ms=round(ms[2], 2)) | (
                    dict(time=dict(prices_ms=[min(c), max(c)], c_bar=round(reach, 1), bound_pct=round(100 * limit / best, 3), expected_excess_pct=round(100 * (mean / best - 1), 3), bound_pct_of_measured=round(100 * limit / sum(r["runs"][arm]["counts"]["draft_ms"] for r in rows), 3),
                                   store_only=dict(drawn=round(drawn[clean] / n, 4), expected=round(store_only / n, 4)),
                                   source_read={s: round(sum(d for k, d in zip(names, drawn) if s in k.partition(":")[2]) / n, 4) for s in "s" + mimir_packs.NEW[cfg.prices]})) if c else {})
    return out if fixed is None else out | dict(always=cfg.always, within_bound=True, bound_pct=None, bound_calls=None)      # nothing is drawn: the bound says nothing about this arm


def spread(values):
    return [round(float(v), 3) for v in np.percentile(values, [50, 95])] if len(values) else None


def latency(rows):
    """median and 95th percentile: ms per token over prompts; ms of replay and of waiting for it over rounds"""
    out = {}
    for a in rows[0]["runs"]:
        rounds = [x for r in rows for x in r["runs"][a].get("rounds", ()) if "replay_ms" in x]
        out[a] = dict(ms_per_token=spread([r["runs"][a]["counts"]["wall_ms"] / len(r["runs"][a]["tokens"]) for r in rows]),
                      replay_ms=spread([x["replay_ms"] for x in rounds]), wait_ms=spread([x["wait_ms"] for x in rounds]))
    return out


def summary(name, rows, gold, prices=None):
    units = Units(rows, "spec" if name == "T" else name)      # Spec-Bench: the two turns of a conversation are drawn together
    parts = {"all": None} | {g: [g] for g in dict.fromkeys(units.group)}
    pairs = {g: {key(a, b): units.pair(a, b, only) for a, b in PAIRS[name]} for g, only in parts.items()}
    ours = [a for a in ARMS[name]]

    def per_token(a, field):
        return units.total(a, field), units.total(a, "tokens")
    calls = {}
    for guide, *others in SAME[name]:
        (r0, t0) = per_token(guide, "rounds")
        for a in others:
            r1, t1 = per_token(a, "rounds")
            calls[key(a, guide)] = interval(lambda v, r1=r1, t1=t1, r0=r0, t0=t0: 100 * ((v @ r1) / (v @ t1) / ((v @ r0) / (v @ t0)) - 1), units.w)
    return dict(prompts=len(rows), table=table(rows, gold), latency=latency(rows), tokens=sum(len(t) for i, t in gold.items() if i in {r["id"] for r in rows}), ratios={g: {k: v[0] for k, v in x.items()} for g, x in pairs.items()}, calls_saved_pct={k: v[1] for k, v in pairs["all"].items() if v[1]},
                tokens_per_draft={a: round(sum(len(x["draft"]) for r in rows for x in r["runs"][a]["rounds"]) / sum(len(r["runs"][a]["rounds"]) for r in rows), 3) for a in ours},
                target_build_ms={a: round(sum(r["runs"][a]["counts"].get("target_build_ms", 0.) for r in rows) / sum(r["runs"][a]["counts"]["rounds"] for r in rows), 3) for a in ours if ARMS[name][a].target_nodes},
                same_drafts={key(a, g[0]): same_drafts(rows, g[0], a) for g in SAME[name] for a in g[1:]}, target_calls_pct=calls,
                draws={a: draw(rows, a, c, priced(c, prices)) for a, c in ARMS[name].items() if len(c.policies) > 1}, output_differences=largest_gap(rows, "outputs"), draft_differences=largest_gap(rows, "drafts"),
                guides={a: guides(rows, a, c, priced(c, prices)) for a, c in ARMS[name].items() if c.means and len(c.policies) > 1}, nodes={a: nodes(rows, a) for a, c in ARMS[name].items() if c.target_nodes and "nodes" in rows[0]["runs"][a]["rounds"][0]},
                mean_sd={key(a, b): deviation(units, a, b) for a, b in PAIRS[name]} if name in "NGHPUVQTIJ" or name in AGAIN else {})


def conditions(name, x):
    """what the script itself asks for ("Đạt khi")"""
    r = x["ratios"]["all"]
    within = all(v["within_bound"] for v in x["draws"].values())
    if name in ("V", "Q", *AGAIN):
        return {"số lượt target của mọi cấu hình cùng tham chiếu lệch mốc dưới 0,5%": all(abs(v[0]) < .5 for v in x["target_calls_pct"].values()), "số lượt (hoặc thời gian) kỳ vọng nằm trong cận của định lý": within}
    if name == "N":
        return {"cận dưới 95% của N4/N3 và N7/N6 đều > 1": min(r[key("N4", "N3")][1], r[key("N7", "N6")][1]) > 1, "N7 không chậm hơn N5 quá 1%": r[key("N7", "N5")][0] >= .99, "cận dưới 95% của N9/N8 ≥ 0,995": r[key("N9", "N8")][1] >= .995,
                "số drafter call kỳ vọng không vượt cận trên của định lý": within}
    if name == "P":
        return {"cận dưới 95% của P5/P2 > 1": r[key("P5", "P2")][1] > 1, "số lượt target của P4 lệch P1 dưới 0,5%": abs(x["target_calls_pct"][key("P4", "P1")][0]) < .5, "thời gian draft kỳ vọng nằm trong cận của định lý": within}
    if name in RIVALS:
        out = {f"cận dưới 95% của {label} so với phương pháp công khai mạnh nhất ≥ 1,05": min(r[key(a, b)][1] for b in RIVALS[name]) >= 1.05 for a, label in (("select", "MimirDraft"), ("moving32", "MimirDraft (kịch bản 12)"))}
        return out | ({f"cận dưới 95% của {label}, không có kho, so với DFlash > 1": r[key(a, DFLASH)][1] > 1 for a, label in (("select_bare", "MimirDraft"), ("moving32_bare", "MimirDraft (kịch bản 12)"))} if name == "H" else {})
    return {}


def verdicts(name, x, gb10=False):
    r, same = x["ratios"]["all"], x["same_drafts"]

    def inside(a, b, low, high):
        return low <= r[key(a, b)][0] <= high

    def lower(a, b):
        return r[key(a, b)][1]
    fine = not x["output_differences"]["above"] and not x["draft_differences"]["above"]
    drawn = all(v["within_bound"] and not v["probabilities_differ"] for v in x["draws"].values())
    if name == "A":
        guided = [key(a, "A1") for a in ("A3", "A5")] + [key(a, "A6") for a in ("A8", "A10")]
        return {"P198": inside("A3", "A1", 1.65, 1.82) and lower("A3", "A1") > 1, "P199": inside("A5", "A1", 1.04, 1.13) and lower("A5", "A1") > .99, "P200": inside("A2", "A1", 1.9, 2.08) and lower("A2", "A3") > 1.05,
                "P201": inside("A4", "A1", .98, 1.1), "P202": inside("A7", "A6", 1.06, 1.18) and lower("A7", "A6") > 1, "P203": inside("A8", "A6", 1.06, 1.18) and lower("A8", "A6") > 1,
                "P204": inside("A9", "A6", .9, 1.), "P205": inside("A10", "A6", .985, 1.05) and lower("A10", "A6") > .99,
                "P206": all(abs(x["target_calls_pct"][k][0]) <= .5 and same[k]["share"] >= .97 for k in guided), "P207": inside("A7", "A2", .99, 1.01),
                "P208": drawn and all(v["above_best_pct"]["made"] <= 1.5 for v in x["draws"].values()), "P209": fine}
    if name == "L":
        return {"P210": inside("select", RECYCLING, 1.62, 1.88) and min(lower("select", RECYCLING), lower("select", SUFFIX)) >= 1.05, "P211": inside("select", "nomem", 1.4, 1.8),
                "P212": inside("select_bare", RECYCLING, 1.42, 1.78) and lower("select_bare", RECYCLING) >= 1.05, "P213": inside("select", "tuned_cost", .95, 1.), "P214": lower("select_noisy", "tuned_noisy") > 1.03, "P215": fine and drawn}
    if name == "B":
        return {"P216": inside("B5", "B1", .955, .985), "P217": inside("B3", "B1", .965, 1.) and inside("B4", "B1", .965, 1.005), "P218": inside("B6", "B5", .99, 1.01), "P219": inside("B7", "B6", 1.005, 1.04),
                "P220": inside("B2", "B1", 1., 1.035), "P221": min(r[key("B10", "B6")][0], r[key("B11", "B7")][0]) >= .985 and max(r[key("B10", "B6")][0], r[key("B11", "B7")][0]) <= 1.01 and min(v["share"] for v in same.values()) >= .97,
                "P222": inside("B8", "B1", .95, 1.005), "P223": inside("B9", "B5", 1., 1.02), "P224": fine and drawn}
    if name == "M":
        return {"P231": inside("M2", "M1", .95, 1.06), "P232": inside("M3", "M1", .98, 1.04), "P233": inside("M4", "M1", 1.07, 1.18), "P234": inside("M5", "M1", 1.07, 1.16) and lower("M5", "M1") > 1,
                "P235": lower("M5", "M2") > 1 and lower("M5", "M3") > 1, "P236": inside("M5", "M4", .97, 1.02), "P237": inside("M6", "M1", 1.05, 1.15) and inside("M7", "M1", 1.06, 1.17),
                "P238": inside("M7", "M6", .995, 1.04), "P239": inside("M8", "M1", .985, 1.01),
                "P240": drawn and all(abs(v[0]) <= .5 for v in x["target_calls_pct"].values()) and min(v["share"] for v in same.values()) >= .97, "P241": fine}
    ruled = all(not v["differ_from_log"] for v in x["guides"].values())
    if name == "N" and gb10:
        return {"P275": lower("N4", "N3") > 1 and lower("N7", "N6") > 1, "P276": inside("N7", "N5", .97, 1.01), "P277": inside("N10", "N1", 1.03, 1.15) and lower("N7", "N10") > 1.03, "P278": fine and drawn and ruled}
    if name == "N":
        moved = [x["guides"][a] for a in ("N4", "N7")]
        return {"P249": inside("N2", "N1", 1.08, 1.14), "P250": inside("N3", "N1", 1.05, 1.09), "P251": inside("N4", "N3", 1.01, 1.06) and lower("N4", "N3") > 1, "P252": inside("N4", "N2", .97, 1.01),
                "P253": inside("N5", "N2", 1.07, 1.13), "P254": inside("N7", "N6", 1.01, 1.13) and lower("N7", "N6") > 1, "P255": inside("N7", "N5", .97, 1.01), "P256": inside("N9", "N8", .99, 1.007),
                "P257": inside("N10", "N1", 1.03, 1.12), "P258": inside("N7", "N10", 1.06, 1.18) and lower("N7", "N10") > 1.04,
                "P259": all(g["changes"] <= 60 and sum(v for k, v in g["share"].items() if k.startswith("mimir")) >= .9 for g in moved) and x["guides"]["N9"]["share"]["tuned:hsrd"] >= .9,
                "P260": drawn and ruled and abs(x["target_calls_pct"][key("N6", "N10")][0]) <= .5 and same[key("N6", "N10")]["share"] >= .94, "P261": fine}
    alike = all(abs(v[0]) <= .5 for v in x["target_calls_pct"].values()) and all(v["share"] >= .93 for v in same.values())
    if name == "P":
        subsets = {a: v for a, v in x["draws"].items() if "time" in v}
        return {"P279": inside("P2", "P1", 1.08, 1.14) and inside("P3", "P1", 1.05, 1.095), "P280": inside("P4", "P3", 1.01, 1.04) and lower("P4", "P3") > 1, "P281": inside("P5", "P2", 1.005, 1.03) and lower("P5", "P2") > 1,
                "P282": inside("P10", "P2", 1.01, 1.04) and inside("P5", "P10", .985, 1.003), "P283": inside("P7", "P2", 1.07, 1.13) and inside("P6", "P1", 1.03, 1.1), "P284": inside("P8", "P6", 1.07, 1.14),
                "P285": inside("P9", "P7", 1.005, 1.04) and lower("P9", "P7") > 1, "P286": all(v["time"]["bound_pct"] <= 2 and v["time"]["expected_excess_pct"] <= .8 for v in subsets.values()),
                "P287": all(v["time"]["store_only"]["drawn"] >= (.7 if a == "P4" else .5) for a, v in subsets.items()), "P288": all(v["wait_ms"] <= .5 and v["replay_ms"] <= 25 for v in subsets.values()), "P289": drawn and ruled and alike, "P290": fine}
    if name == "U":
        return {"P291": inside("U1", "U0", 1.03, 1.11), "P292": inside("U2", "U0", 1.09, 1.15), "P293": inside("U3", "U0", 1.065, 1.105), "P294": inside("U4", "U2", .98, 1.01) and lower("U4", "U3") > 1, "P295": inside("U5", "U3", 1.005, 1.035) and lower("U5", "U3") > 1,
                "P296": inside("U6", "U0", 1.1, 1.17), "P297": inside("U7", "U0", 1.07, 1.12), "P298": inside("U8", "U0", .955, 1.), "P299": inside("U9", "U0", .985, 1.003), "P300": drawn and ruled and alike, "P301": fine}
    if name == "V":
        calls = [x["table"][a]["drafter_calls_per_100"] for a in ("P3", "P10", "P11")]
        return {"P302": inside("P10", "P1", 1.055, 1.1) and inside("P11", "P1", 1.055, 1.1), "P303": inside("P3", "P10", .99, 1.01) and inside("P11", "P10", .99, 1.01), "P304": inside("P4", "P10", 1.005, 1.035) and lower("P4", "P10") > 1,
                "P305": max(calls) <= 1.01 * min(calls), "P306": drawn and ruled and alike, "P307": fine}
    if name == "Q":
        q3, q4 = x["draws"]["Q3"], x["draws"]["Q4"]["time"]
        return {"P308": inside("Q2", "Q1", .955, .99) and r[key("Q2", "Q1")][2] < 1, "P309": inside("Q3", "Q1", .985, 1.003) and inside("Q4", "Q1", .98, 1.003), "P310": inside("Q3", "Q2", 1.01, 1.045) and lower("Q3", "Q2") > 1, "P311": inside("Q5", "Q1", .95, .995),
                "P312": q3["bound_pct"] <= .6 and q3["above_best_pct"]["expected"] <= .5 and q4["bound_pct"] <= 1.2 and q4["expected_excess_pct"] <= .5, "P313": drawn and ruled and alike, "P314": fine}
    close = all(abs(v[0]) <= .5 for v in x["target_calls_pct"].values()) and all(v["share"] >= .9 for v in same.values())        # with nodes for the target
    if name == "T":
        return {"P319": inside("T4", TARGET, 1.85, 2.3), "P320": inside("T4", RECYCLING, 1.2, 1.5) and lower("T4", RECYCLING) > 1.15, "P321": inside("T2", "T1", .99, 1.08), "P322": inside("T4", "T1", .985, 1.06) and lower("T4", "T1") > .98,
                "P323": inside("T5", "T3", .975, 1.01), "P324": all(v[key("T4", RECYCLING)][0] > 1 for v in x["ratios"].values()), "P325": drawn and ruled and close, "P326": fine}
    if name in ("I", "J"):
        public = min(r[key("select", b)][0] for b in (SUFFIX, RECYCLING)), min(lower("select", b) for b in (SUFFIX, RECYCLING))
        noisy = lower("select_noisy", "tuned_noisy") > 1 and lower("moving_noisy", "tuned_noisy") > 1
        if name == "I":
            return {"P327": inside("select", TARGET, 3.3, 3.8), "P328": 1.65 <= public[0] <= 2. and public[1] >= 1.05, "P329": inside("select", "tuned", .965, 1.005), "P330": inside("moving", "select", .99, 1.015), "P331": inside("select_noisy", "tuned_noisy", 1.03, 1.11) and noisy,
                    "P332": inside("select_noisy", "select", .965, 1.005), "P333": inside("tuned", "tuned_cost", .96, 1.01) and inside("learned", "learned_cost", .96, 1.01), "P334": drawn and ruled and close, "P335": fine}
        return {"P336": inside("select", TARGET, 3.5, 4.1), "P337": 1.75 <= public[0] <= 2.05 and public[1] >= 1.05, "P338": inside("select", "tuned", .96, 1.005), "P339": inside("moving", "select", .985, 1.015), "P340": inside("select_noisy", "tuned_noisy", 1.03, 1.1) and noisy,
                "P341": inside("select_noisy", "select", .975, 1.005), "P342": drawn and ruled and close, "P343": fine}
    if name in RIVALS:
        strongest = min(r[key("select", b)][0] for b in RIVALS[name]), min(lower("select", b) for b in RIVALS[name])
        if name == "G":
            return {"P263": 1.8 <= strongest[0] <= 2.2 and strongest[1] >= 1.05, "P264": inside("select", "tuned_cost", .95, 1.), "P265": lower("select_noisy", "tuned_noisy") > 1.03, "P266": inside("tuned_cost32", "tuned_cost", 1.05, 1.17),
                    "P267": inside("moving32", "select", 1.05, 1.17), "P268": fine and drawn and ruled}
        return {"P269": inside("select", DFLASH, 1.28, 1.48) and strongest[1] >= 1.05, "P270": inside("select_bare", DFLASH, 1.12, 1.42) and lower("select_bare", DFLASH) > 1, "P271": lower("select_noisy", "tuned_noisy") > 1.03,
                "P272": inside("tuned_cost32", "tuned_cost", 1.05, 1.17), "P273": inside("moving32", "select", 1.05, 1.17), "P274": fine and drawn and ruled}
    if name == "D":
        return {"P244": inside("select", TARGET, 3., 3.9), "P245": fine and drawn}
    if name in (*ORDERS, *AGAIN):
        return {}
    return {"P225": inside("C1", "C0", .87, .93), "P226": inside("C2", "C1", 1.04, 1.12), "P227": all(r[key(f"C{k}", "C0")][0] >= .985 for k in (6, 7, 8)),
            "P228": all(.97 <= r[key(f"C{k}", "C0")][0] <= 1. for k in (3, 4, 5)), "P229": drawn and min(v["share"] for v in same.values()) >= .97, "P230": fine}


def again_verdicts(found, parts):
    """package O; `parts`: the results of O1, O2 and O3"""
    x = found[key("P10", "P1")]["pooled"][0]
    sound = all(not p["output_differences"]["above"] and not p["draft_differences"]["above"] and all(v["within_bound"] and not v["probabilities_differ"] for v in p["draws"].values()) and all(not v["differ_from_log"] for v in p["guides"].values())
                and all(abs(v[0]) <= .8 for v in p["target_calls_pct"].values()) for p in parts)
    return {"P315": bool(1.045 <= x <= 1.11 and .99 <= found[key("P3", "P10")]["pooled"][0] <= 1.01 and all(v["sd_between"] <= .015 for v in found.values())), "P316": bool(sound)}


def probe_verdicts(probed):
    def holds(x):
        return bool(sum(v["differ"] for v in x["policies"].values()) <= .03 * x["rounds"] * len(x["policies"]) and all(v["sum_of_gaps_pct"] <= 1 for v in x["policies"].values()) and x["drawn_policy_equal"] and x["rounds"] >= .9 * x["asked"])
    return {k: holds(probed[a]) for a, k in (("M5", "P317"), ("N4", "P318")) if a in probed}


def score(name, rows, gold, gb10=False, prices=None):
    x = summary(name, rows, gold, prices)
    whole = len(rows) == FULL[name]
    out = dict(result=x, verdicts={k: bool(v) for k, v in verdicts(name, x, gb10).items()} if whole else {}, conditions={k: bool(v) for k, v in conditions(name, x).items()} if whole else {})
    failed = [k for k, v in out["verdicts"].items() if not v]
    broken = x["output_differences"]["above"] or x["draft_differences"]["above"] or any(v["probabilities_differ"] or not v["within_bound"] for v in x["draws"].values()) or any(v["differ_from_log"] for v in x["guides"].values())
    out["next"] = ("Kiểm code trước khi dùng số liệu: có chỗ lệch không phải hòa điểm, hoặc phép rút hay tham chiếu không đúng công thức." if broken else
                   "Không đạt: " + ", ".join(failed) + "." if failed else "Mọi dự đoán đều đứng." if out["verdicts"] else "Gói chưa đủ câu, chưa chấm dự đoán.")
    return out


def quality(rows, source, gold, out):
    """package D: quality.csv and divergence.csv, and what they add up to"""
    from mimir_quality import gold as answers, grade
    files = load_files(source, ("texts_D.json", "divergence_D.json"))
    if "texts_D.json" not in files or len(rows) != FULL["D"]:
        return {}
    texts, truth, eos, right, lines = files["texts_D.json"], answers(), mimir_packs.workload("D")[5], {}, []
    for r in rows:
        for a in ARMS["D"] | {TARGET: None}:
            tokens = r["runs"][a]["tokens"]
            found, ok = grade(r["dataset"], texts[r["id"]][a], truth[r["id"]])
            cut = len(tokens) >= LIMITS["D"] and tokens[-1] not in eos
            right[r["id"], a] = ok
            lines.append(dict(id=r["id"], dataset=r["dataset"], config=a, output=texts[r["id"]][a], extracted=found or "", correct=int(ok), truncated=int(cut), tokens=len(tokens)))
    with (out/"quality.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, [*lines[0]])
        w.writeheader()
        w.writerows(lines)
    table = {}
    for d in (*dict.fromkeys(r["dataset"] for r in rows), "all"):
        ids = [r["id"] for r in rows if d in (r["dataset"], "all")]
        mine = {a: [x for x in lines if x["config"] == a and x["id"] in set(ids)] for a in (TARGET, "select")}
        table[d] = dict(prompts=len(ids), correct={a: sum(x["correct"] for x in v) for a, v in mine.items()}, truncated={a: sum(x["truncated"] for x in v) for a, v in mine.items()},
                        only_target=[i for i in ids if right[i, TARGET] and not right[i, "select"]], only_select=[i for i in ids if right[i, "select"] and not right[i, TARGET]],
                        tokens_per_output={a: round(sum(x["tokens"] for x in v) / len(v), 1) for a, v in mine.items()})
    result = dict(quality=table)
    places = files.get("divergence_D.json")
    if places is not None:
        fields = ["id", "arm", "position", "reference_token", "other_token", "reference_fp16", "other_fp16", "reference_fp32", "other_fp32", "fp16_choice", "fp32_choice"]
        with (out/"divergence.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fields)
            w.writeheader()
            w.writerows(places)
        side = [("target" if x["fp32_choice"] == x["reference_token"] else "MimirDraft" if x["fp32_choice"] == x["other_token"] else "neither") for x in places]
        gaps = [[abs(x["reference_fp16"] - x["other_fp16"]), abs(x["reference_fp32"] - x["other_fp32"])] for x in places]
        result["divergence"] = dict(places=len(places), fp32_sides_with={k: side.count(k) for k in ("target", "MimirDraft", "neither")},
                                    gap_fp16=spread([g[0] for g in gaps]), gap_fp32=spread([g[1] for g in gaps]))
    return result


def answers(name, rows, source, gold_runs):
    """right answers of every arm of packages N and G, outputs of 256 tokens at most"""
    from mimir_quality import gold as reference, grade
    texts = load_files(source, (f"texts_{name}.json",)).get(f"texts_{name}.json")
    if not texts or len(rows) != FULL[name] or set(texts) != {r["id"] for r in rows}:
        return {}
    truth, known, out = reference(), {}, {}
    for r in rows:
        for a, text in texts[r["id"]].items():
            if (r["id"], text) not in known:        # most arms write the same text
                known[r["id"], text] = grade(r["dataset"], text, truth[r["id"]])[1]
            out.setdefault(a, [0, 0])
            out[a] = [out[a][0] + known[r["id"], text], out[a][1] + (len(r["runs"][a]["tokens"]) >= mimir_packs.LIMIT)]
    return {a: dict(correct=int(c), at_limit=n) for a, (c, n) in out.items()}


def seeds(source):
    """N7 with three seeds of the draw (seeds_N.json)"""
    x = load_files(source, ("seeds_N.json",)).get("seeds_N.json")
    if not x:
        return {}
    pairs, first = x["against_first"], []
    for v in pairs.values():
        parted = v["prompts_that_part"][:1]
        d = {} if not parted else next((y for y in (parted[0].get("draft"), parted[0].get("output")) if y and "reference_minus_other" in y), {})
        first.append(dict(at=parted[0]["at"], prompt=parted[0]["id"], logit_gap=abs(d["reference_minus_other"]) if d else None) if parted else None)
    return dict(prompts=len(x["prompts"]), seeds=x["seeds"], rounds_equal={s: [v["same"], v["rounds"]] for s, v in pairs.items()}, prompts_that_part={s: len(v["prompts_that_part"]) for s, v in pairs.items()}, first_difference=first,
                same_guides=[x["guides"][s] == x["guides"][str(x["seeds"][0])] for s in pairs], verdicts={"P262": all(v["same"] >= .85 * v["rounds"] for v in pairs.values()) and all(f is None or f["logit_gap"] is None or f["logit_gap"] <= .125 for f in first)})


def replays(source, file="probes_R.json"):
    """how far the replayed calls V are from the calls of a real draft by the same policy from the same state"""
    x = load_files(source, (file,)).get(file)
    if not x or not x["rounds"]:
        return {}
    rows, names, out = x["rounds"], x["policies"], {}
    for k, n in enumerate(names):
        gap = [r["calls"][k] - r["V"][k] for r in rows]
        real = sum(r["calls"][k] for r in rows)
        out[n if n not in out else n + " (2)"] = dict(calls=real, V=sum(r["V"][k] for r in rows), differ=sum(g != 0 for g in gap), largest=max(map(abs, gap)), sum_of_gaps_pct=round(100 * sum(map(abs, gap)) / real, 3), same_draft=sum(r["same_draft"][k] for r in rows))
    return dict(rounds=len(rows), asked=x.get("asked", len(rows)), guides_seen=len({r["guide"] for r in rows if "guide" in r}), policies=out, drawn_policy_equal=all(r["calls"][r["policy"]] == r["V"][r["policy"]] for r in rows if r["same_draft"][r["policy"]]))


def replay_table(title, found):
    return [f"# {title}", "", f"{found['rounds']} vòng rút ngẫu nhiên; mỗi chính sách nháp thật từ cùng một trạng thái.", "", "| Chính sách | lượt thật | lượt phát lại | số vòng lệch | lệch lớn nhất | tổng độ lệch (%) | bản nháp giống hệt |", "|---|---|---|---|---|---|---|",
            *(f"| {n} | {v['calls']} | {v['V']} | {v['differ']} | {v['largest']} | {v['sum_of_gaps_pct']} | {v['same_draft']} |" for n, v in found["policies"].items()), ""]


def repeated(phases):
    """package O: the three repetitions beside each other, and as one sample of 100 prompts"""
    rows, out = [r for o in AGAIN for r in phases[o]], {}
    units = Units(rows, "O")            # rows of one prompt add up in one unit
    assert len(units.units) == REPEATED
    for a, b in PAIRS[AGAIN[0]]:
        each = [Units(phases[o], o).pair(a, b) for o in AGAIN]
        speed = [x[0][0] for x in each]
        whole = units.pair(a, b)
        out[key(a, b)] = dict(each=[x[0] for x in each], mean=round(float(np.mean(speed)), 4), sd_between=round(float(np.std(speed, ddof=1)), 4), pooled=whole[0], drafter_calls_saved_pct=whole[1])
    return out


def timed(source):
    """the replays of P4 timed again with one thread and with two (replay_P.json)"""
    x = load_files(source, ("replay_P.json",)).get("replay_P.json")
    return dict(rounds=len(next(iter(x["ms"].values()))), policies=x["policies"], ms={k: dict(mean=round(float(np.mean(v)), 2), p95=round(float(np.percentile(v, 95)), 2), max=max(v)) for k, v in x["ms"].items()}) if x else {}


def load_files(source, names):
    source = Path(source)
    if source.is_dir():
        return {n: json.loads((source/n).read_bytes()) for n in names if (source/n).is_file()}
    with ZipFile(source) as z:
        return {n: json.loads(z.read(n)) for n in names if n in z.namelist()}


def label(name, arm):
    text = NAMES[name].get(arm, arm)
    return f"{arm}. {text}" if arm[0] in "ABCMNSPUQT" and arm[1:].isdigit() else text


def markdown(name, s, manifest):
    x = s["result"]
    lines = [f"# {TITLES[name]}", "", s["next"], "", f"{x['prompts']}/{FULL[name]} câu, W = 64."]
    if manifest.get("costs"):
        lines += ["", "| Hằng số | ms mỗi lượt drafter | ms mỗi lượt target | token mỗi giây | một lượt đáng giá (token) |", "|---|---|---|---|---|"]
        lines += [f"| {n} | {c['q_ms']:.2f} | {c.get('p_ms', 0):.1f} | {1000 * c['rate']:.2f} | {c['q_ms'] * c['rate']:.2f} |" for n, c in manifest["costs"].items()]
    if manifest.get("prices"):
        v = manifest["prices"]
        lines += ["", "| Nguồn mới của chính sách | " + " | ".join(v["fitted"]) + " |", "|---" * (len(v["fitted"]) + 1) + "|", "| ms mỗi lượt drafter, đo | " + " | ".join(f"{v['measured'][k]:.2f}" for k in v["fitted"]) + " |", "| ms mỗi lượt drafter, dùng trong phép rút | " + " | ".join(f"{x:.2f}" for x in v["fitted"].values()) + " |",
                  "", f"`s`: có kho, `-`: không có kho, số: bao nhiêu nguồn khác. Đo lại bản không nguồn mới ở cuối: {v['again']:.2f} ms."]
    if manifest.get("target_nodes"):
        lines += ["", f"Số nút thêm ở target, chọn trên câu ngoài holdout: {manifest['target_nodes']}."]
    lines += ["", "| Cấu hình | token/giây | lượt drafter /100 | lượt target /100 | token mỗi bản nháp | tỉ trọng drafter | khớp target |", "|---|---|---|---|---|---|---|"]
    for a in NAMES[name]:
        v = x["table"].get(a)
        if v:
            q = v["drafter_calls_per_100"] > 0
            lines.append(f"| {label(name, a)} | " + " | ".join(map(str, [v["tokens_per_second"], v["drafter_calls_per_100"] if q else "–", v["target_calls_per_100"], x["tokens_per_draft"].get(a, "–"), v["drafter_time_share"] if q else "–", v["same_output_as_target"]])) + " |")
    lines += ["", "Trung vị và phân vị 95%:", "", "| Cấu hình | ms mỗi token, theo câu | phát lại, ms/vòng | target chờ, ms/vòng |", "|---|---|---|---|"]
    lines += [f"| {label(name, a)} | " + " | ".join("–" if v is None else f"{v[0]}; {v[1]}" for v in x["latency"][a].values()) + " |" for a in NAMES[name] if a in x["latency"]]
    groups = list(x["ratios"])
    lines += ["", "Tỉ số tốc độ, CI 95%:", "", "| A nhanh hơn B | " + " | ".join(groups) + " |", "|---" * (len(groups) + 1) + "|"]
    lines += [f"| {a} / {b} | " + " | ".join(ci(x["ratios"][g][key(a, b)]) for g in groups) + " |" for a, b in PAIRS[name]]
    if x["same_drafts"]:
        lines += ["", "| Cùng tham chiếu | vòng có bản nháp giống hệt | lượt target mỗi token (%) |", "|---|---|---|"]
        lines += [f"| {k} | {v['same']}/{v['rounds']} ({100 * v['share']:.2f}%) | {ci(x['target_calls_pct'][k], 2)} |" for k, v in x["same_drafts"].items()]
    if x["draws"]:
        lines += ["", "| Selection | chính sách tốt nhất | hơn tốt nhất (%) | cận (%) | rút nhiều nhất | phát lại, chờ (ms/vòng) |", "|---|---|---|---|---|---|"]
        for a, v in x["draws"].items():
            top = max(v["drawn_share"], key=v["drawn_share"].get)
            lines.append(f"| {label(name, a)} | {v['best']} | {v['above_best_pct']['made']} | {'không rút' if v.get('always') else v['bound_pct']}{'' if v['within_bound'] else ' VI PHẠM'} | {top} ({v['drawn_share'][top]}) | {v['replay_ms']}, {v['wait_ms']} |")
    if x["guides"]:
        lines += ["", "| Tham chiếu | số lần đổi | lần đổi cuối (vòng) | số vòng mỗi chính sách làm tham chiếu | khác với dãy tính lại từ V |", "|---|---|---|---|---|"]
        lines += [f"| {label(name, a)} | {v['changes']} | {v['last_change']} | " + "; ".join(f"{n} {c}" for n, c in v["rounds"].items() if c) + f" | {v['differ_from_log']} |" for a, v in x["guides"].items()]
        lines += ["", "| Selection | số lượt kỳ vọng | chính sách tốt nhất | cận trên của định lý |", "|---|---|---|---|"]
        lines += [f"| {label(name, a)} | {v['expected_calls']} | {v['best_calls']} | {'–' if v.get('always') else v['bound_calls']}{' (ms)' if 'time' in v else ''} |" for a, v in x["draws"].items()]
    if timed_draws := {a: v for a, v in x["draws"].items() if "time" in v}:
        lines += ["", "| Rút theo thời gian | c̄ (ms) | cận, % thời gian draft | vượt tập con tốt nhất, kỳ vọng (%) | tập con tốt nhất | vòng chỉ tra kho | vòng có tra từng nguồn |", "|---|---|---|---|---|---|---|"]
        lines += [f"| {label(name, a)} | {v['time']['c_bar']} | {v['time']['bound_pct']} | {v['time']['expected_excess_pct']} | {v['best']} | {v['time']['store_only']['drawn']} | " + "; ".join(f"{s} {n}" for s, n in v["time"]["source_read"].items()) + " |" for a, v in timed_draws.items()]
    if x["nodes"]:
        lines += ["", "| Nút thêm ở target | nút mỗi vòng | token nhận từ các nút đó, trên 100 token |", "|---|---|---|"]
        lines += [f"| {label(name, a)} | {v['per_round']} | {v['tokens_accepted_per_100']} |" for a, v in x["nodes"].items()]
    if x["mean_sd"]:
        lines += ["", "Tỉ số tốc độ, trung bình ± độ lệch chuẩn bootstrap: " + "; ".join(f"{k} {m:.4f} ± {d:.4f}" for k, (m, d) in x["mean_sd"].items()) + "."]
    if s.get("answers"):
        lines += ["", "| Câu trả lời đúng (output tối đa 256 token) | đúng | chạm giới hạn |", "|---|---|---|"] + [f"| {label(name, a)} | {v['correct']}/{x['prompts']} | {v['at_limit']} |" for a, v in s["answers"].items()]
    if x["target_build_ms"]:
        lines += ["", f"Dựng cây ở target, ms mỗi vòng (đã tính vào thời gian): {x['target_build_ms']}."]
    lines += ["", f"Lệch output so với target: {x['output_differences']['differences']} chỗ, chênh logit lớn nhất {x['output_differences']['largest']}. Lệch bản nháp: chênh logit lớn nhất {x['draft_differences']['largest']}.", ""]
    if s.get("quality"):
        lines += ["| Bộ | số câu | target đúng | MimirDraft đúng | chỉ target đúng | chỉ MimirDraft đúng | bị cắt (target, MimirDraft) | token mỗi output |", "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {d} | {v['prompts']} | {v['correct'][TARGET]} | {v['correct']['select']} | {len(v['only_target'])} | {len(v['only_select'])} | {v['truncated'][TARGET]}, {v['truncated']['select']} | {v['tokens_per_output'][TARGET]} |" for d, v in s["quality"].items()] + [""]
    if s.get("divergence"):
        v = s["divergence"]
        lines += [f"FP32 ở {v['places']} chỗ output lệch target: chọn token của target {v['fp32_sides_with']['target']} lần, của MimirDraft {v['fp32_sides_with']['MimirDraft']} lần, token khác {v['fp32_sides_with']['neither']} lần. Chênh logit (trung vị; phân vị 95%): FP16 {v['gap_fp16']}, FP32 {v['gap_fp32']}.", ""]
    if s.get("conditions"):
        lines += ["| Điều kiện của kịch bản | Kết quả |", "|---|---|"] + [f"| {k} | {'đạt' if v else '**không đạt**'} |" for k, v in s["conditions"].items()] + [""]
    if s["verdicts"]:
        lines += ["| Dự đoán | Kết quả |", "|---|---|"] + [f"| {k} | {'đứng' if v else 'hỏng'} |" for k, v in s["verdicts"].items()]
    return "\n".join(lines) + "\n"


def write_rounds(phases, out):
    with (out/"per_round.jsonl").open("w") as f:
        for name, rows in phases.items():
            for r in rows:
                for arm, cfg in ARMS[name].items():
                    for i, x in enumerate(r["runs"][arm]["rounds"] if len(cfg.policies) > 1 or cfg.means else ()):
                        f.write(json.dumps(dict(pack=name, prompt=r["id"], arm=arm, round=i) | {k: x[k] for k in ("offset", "draft", "main_accepted", "q_packets", "policy", "p", "V", "E", "replay_ms", "wait_ms", "guide", "ybar", "rate", "nodes") if k in x}
                                           | (dict(from_nodes=x["accepted"] - x["main_accepted"]) if "nodes" in x else {})) + "\n")
    with (out/"per_prompt.csv").open(newline="") as f:
        lines = list(csv.DictReader(f))
    with (out/"per_prompt.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, [*lines[0], "policies"])
        w.writeheader()
        w.writerows(x | dict(policies=" ".join(ARMS[x["test"]][x["arm"]].policies) if x["arm"] in ARMS[x["test"]] else "") for x in lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-answers", action="store_true", help="do not grade the outputs, which runs the programs that the models wrote")
    args = parser.parse_args()
    phases, manifest = load(args.results, tuple(ARMS))
    phases = {n: rows for n, rows in phases.items() if rows}
    if not phases:
        raise SystemExit("No finished prompt yet")
    args.out.mkdir(parents=True, exist_ok=True)
    scores, report, gold = {}, [], {}
    for name, rows in phases.items():
        about = manifest["packs"].get("R" if name in ORDERS else "O" if name in AGAIN else name, {})
        own = {r["id"]: list(r["runs"][TARGET]["tokens"]) for r in rows if TARGET in r["runs"]} or (
            {r["id"]: list(r["runs"][TARGET]["tokens"]) for r in phases["G"]} if about.get("targets") == "G" else known_targets())
        if TARGET not in rows[0]["runs"]:       # package D has longer outputs of the same prompts
            gold |= own
        scores[name] = score(name, rows, own, gb10="targets" in about, prices=about.get("prices"))
        if name in "NGPUVQI" and not args.no_answers:
            scores[name]["answers"] = answers(name, rows, args.results, own)
        if name == "D":
            more = quality(rows, args.results, own, args.out)
            scores[name] |= more
            if more:
                whole = more["quality"]["all"]
                scores[name]["verdicts"] |= {"P242": 330 <= whole["tokens_per_output"][TARGET] <= 600 and whole["truncated"][TARGET] <= 30, "P243": abs(whole["correct"][TARGET] - whole["correct"]["select"]) <= 6}
                if more.get("divergence", {}).get("places"):
                    v = more["divergence"]
                    scores[name]["verdicts"]["P246"] = v["fp32_sides_with"]["neither"] <= .05 * v["places"] and .3 <= v["fp32_sides_with"]["target"] / v["places"] <= .7
        report.append(markdown(name, scores[name], about))
    if found := timed(args.results):
        scores["replay_threads"] = found
        report.append("\n".join(["# Phát lại 32 chính sách với một và hai luồng CPU", "", f"{found['rounds']} vòng đầu của P4, đo riêng khi GPU rảnh.", "", "| Luồng | trung bình, ms/vòng | phân vị 95% | lớn nhất |", "|---|---|---|---|",
                                *(f"| {k} | {v['mean']} | {v['p95']} | {v['max']} |" for k, v in found["ms"].items()), ""]))
    if found := seeds(args.results):
        if "targets" in manifest["packs"].get("N", {}):         # on a GB10; P262 is about session 17
            found["verdicts"] = {}
        scores["seeds"] = found
        report.append("\n".join(["# N7 với ba seed của phép rút", "", f"{found['prompts']} câu ngoài holdout, không tính giờ. Dựng lại từ log cho đúng mọi V và tham chiếu (kiểm lúc chạy).", "",
                                *(f"- Seed {s}: {a}/{b} vòng giống hệt seed đầu (bản nháp, output, V, tham chiếu); {found['prompts_that_part'][s]} câu có chỗ lệch; chỗ lệch đầu tiên: {f or 'không có'}." for (s, (a, b)), f in zip(found["rounds_equal"].items(), found["first_difference"])),
                                "", *(f"{k}: {'đứng' if v else 'hỏng'}" for k, v in found["verdicts"].items()), ""]))
    if found := replays(args.results):
        scores["replay"] = found | dict(verdicts={"P247": sum(v["differ"] for v in found["policies"].values()) <= .03 * found["rounds"] * len(found["policies"]) and found["drawn_policy_equal"]})
        report.append("\n".join([*replay_table("Sai số của phát lại", found), f"P247: {'đứng' if scores['replay']['verdicts']['P247'] else 'hỏng'}", ""]))
    if all(len(phases.get(o, ())) == REPEATED for o in ORDERS):
        runs = {f"{o} {a}": scores[o]["result"]["table"][a] for o in ORDERS for a in ARMS[o]}
        calls, speed = [float(v["drafter_calls_per_100"]) for v in runs.values()], [float(v["tokens_per_second"]) for v in runs.values()]
        scores["repeats"] = dict(drafter_calls_per_100=calls, tokens_per_second=speed, calls_range_pct=round(100 * (max(calls) / min(calls) - 1), 2), speed_range_pct=round(100 * (max(speed) / min(speed) - 1), 2))
        scores["repeats"]["verdicts"] = {"P248": bool(scores["repeats"]["calls_range_pct"] <= 2.5)}
        report.append(f"# M5 lặp lại: 3 thứ tự câu × 3 seed\n\nLượt drafter /100: {calls}, chênh {scores['repeats']['calls_range_pct']}%. Token/giây: {speed}, chênh {scores['repeats']['speed_range_pct']}%. P248: {'đứng' if scores['repeats']['verdicts']['P248'] else 'hỏng'}\n")
    probed = {a: found for a in mimir_packs.ARMS["E"] if (found := replays(args.results, f"probes_E_{a}.json"))}
    if probed:
        scores["replay_E"] = probed | dict(verdicts=probe_verdicts(probed))
        for a, found in probed.items():
            report.append("\n".join(replay_table(f"Kịch bản 13, gói E: sai số của phát lại, {a} ({'tham chiếu cố định' if a == 'M5' else 'tham chiếu thay đổi'})", found)))
        report.append("\n".join(["| Dự đoán | Kết quả |", "|---|---|", *(f"| {k} | {'đứng' if v else 'hỏng'} |" for k, v in scores["replay_E"]["verdicts"].items()), ""]))
    if all(len(phases.get(o, ())) == REPEATED for o in AGAIN):
        found = repeated(phases)
        scores["again"] = dict(ratios=found, verdicts=again_verdicts(found, [scores[o]["result"] for o in AGAIN]))
        report.append("\n".join(["# Ba lần lặp: thứ tự câu và seed 1, 2, 3, mỗi lần 100 câu", "", "| A nhanh hơn B | lần 1 | lần 2 | lần 3 | trung bình ± độ lệch chuẩn giữa các lần | gộp, CI 95% | bớt lượt drafter, gộp (%) |", "|---|---|---|---|---|---|---|",
                                *(f"| {k} | " + " | ".join(ci(y) for y in v["each"]) + f" | {v['mean']} ± {v['sd_between']} | {ci(v['pooled'])} | {ci(v['drafter_calls_saved_pct'], 2)} |" for k, v in found.items()), "",
                                "| Dự đoán | Kết quả |", "|---|---|", *(f"| {k} | {'đứng' if v else 'hỏng'} |" for k, v in scores["again"]["verdicts"].items()), ""]))
    (args.out/"scores.json").write_text(json.dumps(scores, indent=1, ensure_ascii=False) + "\n")
    (args.out/"report.md").write_text("\n".join(report))
    export(phases, args.out, gold or {"": []})
    write_rounds(phases, args.out)
    print("\n".join(report))


if __name__ == "__main__":
    main()
