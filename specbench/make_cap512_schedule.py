"""Schedule for the cap-512 MT-Bench rerun (P82-P86): 80 dialogues x 2 turns, six arms.

Williams design for six arms (6 sequences; every arm in every position once and every ordered pair adjacent once per
block of six rows). Within each turn the 80 question IDs are shuffled with a fixed seed and assigned to sequences in
turn, so each arm sits in each position 13 or 14 times per turn (80 is not a multiple of 6). Rows of both turns are
then interleaved in a fixed shuffled order. Category labels come from the main schedule."""
import csv
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
ARMS6 = ("AR", "TR", "PLD", "SD", "A11", "A01")


def williams(n):
    base = [0]
    lo, hi = 1, n - 1
    while len(base) < n:
        base.append(lo); lo += 1
        if len(base) < n:
            base.append(hi); hi -= 1
    return [[(b + shift) % n for b in base] for shift in range(n)]


def build(arms=ARMS6, seed="specbench-cap512-v1"):
    cats = {int(r["question_id"]): r["category"] for r in csv.DictReader((HERE/"schedule.csv").open(encoding="utf-8-sig"))
            if r["group"] == "mt"}
    seqs = williams(len(arms))
    rng = random.Random(seed)
    rows = []
    for turn in (1, 2):
        ids = sorted(cats)
        rng.shuffle(ids)
        for i, qid in enumerate(ids):
            order = [arms[j] for j in seqs[i % len(seqs)]]
            rows.append(dict(group="mt", question_id=qid, category=cats[qid], turn=turn, sequence=i % len(seqs),
                             **{f"arm{k+1}": a for k, a in enumerate(order)}))
    rng.shuffle(rows)
    for run, r in enumerate(rows, 1):
        r["run"] = run
    return rows


if __name__ == "__main__":
    rows = build()
    cols = ["run", "group", "question_id", "category", "turn", "sequence"] + [f"arm{i}" for i in range(1, len(ARMS6)+1)]
    with (HERE/"schedule_cap512.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print(len(rows), "rows")
