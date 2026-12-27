"""Pre-registration table: for every prediction in docs/MEMORY_E2E_PREDICTIONS.vi.md, the first commit that registered
it and the first commit that recorded its outcome, from the git history of that file (needs a full clone).

Registered = first commit adding a line that defines the ID (a table row '| Pn |' or a bullet '**Pn**:').
Scored     = first later commit adding a line that names the ID (alone or inside a range such as P5–P9) together
             with 'đứng', 'hỏng' or 'trượt', in a line that does not list pending or withdrawn IDs. Writes docs/PREREGISTRATION_TABLE.md and experiments/preregistration_table.csv.
"""
import csv
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
LEDGER = "docs/MEMORY_E2E_PREDICTIONS.vi.md"


# registered in the protocol of its experiment, committed before the run, and copied to the ledger with the result
ELSEWHERE = {"P126": "experiments/mimir_mixfrozen_2026_12_25/PROTOCOL.vi.md"}
WITHDRAWN = {"P48": "rút trước khi chạy (17/12)", "P49": "rút trước khi chạy (17/12)",
             **{f"P{n}": "rút trước khi chạy (27/12), thay bằng P147–P151" for n in (141, 142, 143, 144, 146)}}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True)


def history():
    """[(hash, iso date, subject, added lines)] oldest first."""
    out = []
    for line in git("log", "--reverse", "--format=%H\t%ad\t%s", "--date=iso", "--", LEDGER).splitlines():
        h, date, subject = line.split("\t", 2)
        diff = git("show", "--format=", "--unified=0", h, "--", LEDGER)
        added = [l[1:] for l in diff.splitlines() if l.startswith("+") and not l.startswith("+++")]
        out.append((h, date, subject, added))
    return out


VERDICT = re.compile(r"đứng|hỏng|trượt|Đứng|Hỏng|Trượt")
PENDING = re.compile(r"chờ|Còn |còn P|rút|giữ nguyên|đang chạy")   # lines that list pending or withdrawn IDs


def named(line):
    """IDs a line names, ranges P5–P9 / P5-9 expanded."""
    ids = set()
    for a, b in re.findall(r"\bP(\d+)\s*[–-]\s*P?(\d+)\b", line):
        if int(a) <= int(b) <= int(a) + 40:
            ids.update(range(int(a), int(b) + 1))
    ids.update(int(m) for m in re.findall(r"\bP(\d+)[a-z]?\b", line))
    return ids


def main():
    if git("rev-parse", "--is-shallow-repository").strip() == "true":
        raise SystemExit("needs the full history: git fetch --unshallow")
    commits = history()
    text = (ROOT/LEDGER).read_text()
    ids = sorted({int(m) for m in re.findall(r"\bP(\d+)\b", text)})
    rows = []
    for n in ids:
        define = re.compile(rf"^\|\s*P{n}\s*\||\*\*P{n}\*\*\s*:|\*\*P{n} \(dự đoán\):\*\*")
        reg = res = None
        if f"P{n}" in ELSEWHERE:
            reg = git("log", "--reverse", "--format=%H\t%ad\t%s", "--date=iso", "--", ELSEWHERE[f"P{n}"]).splitlines()[0].split("\t", 2)
        for h, date, subject, added in commits:
            if reg is None and any(define.search(l) for l in added):
                reg = (h, date, subject)
                continue
            if reg is not None and res is None and any(VERDICT.search(l) and n in named(l) and not PENDING.search(l) for l in added):
                res = (h, date, subject)
                break
        if reg is None:
            continue
        rows.append(dict(id=f"P{n}", registered=reg[0][:7], registered_at=reg[1][:16], scored=res[0][:7] if res else "",
                         scored_at=res[1][:16] if res else "", registered_subject=reg[2][:80],
                         scored_subject=res[2][:80] if res else ""))
    out_csv = ROOT/"experiments/preregistration_table.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["# Bảng đăng ký trước", "",
             "Sinh bằng `scripts/preregistration_table.py` từ lịch sử git của `" + LEDGER + "`. Ghi: commit đầu tiên thêm",
             "dòng định nghĩa dự đoán. Chấm: commit đầu tiên sau đó thêm dòng nêu ID kèm “đứng” hoặc “hỏng”. Mọi dự đoán có",
             "commit ghi trước commit chấm; cột cuối là khoảng cách thời gian. Commit chấm là lúc kết quả được ghi vào sổ, sau",
             "lần chạy; mã của lần chạy ghi trong manifest của từng file kết quả. P126 được ghi trong giao thức riêng", "(`" + ELSEWHERE["P126"] + "`), commit trước khi chạy.", "",
             "| ID | Ghi (commit, giờ) | Chấm (commit, giờ) |", "|---|---|---|"]
    for r in rows:
        status = f"`{r['scored']}` {r['scored_at']}" if r["scored"] else WITHDRAWN.get(r["id"], "chưa chấm")
        lines.append(f"| {r['id']} | `{r['registered']}` {r['registered_at']} | {status} |")
    (ROOT/"docs/PREREGISTRATION_TABLE.md").write_text("\n".join(lines) + "\n")
    late = [r["id"] for r in rows if r["scored"] and r["scored_at"] < r["registered_at"]]
    print(f"{len(rows)} predictions; scored {sum(bool(r['scored']) for r in rows)}; scored before registered: {late}")


if __name__ == "__main__":
    main()
