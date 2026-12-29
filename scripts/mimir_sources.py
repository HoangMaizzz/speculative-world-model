"""The three real sources that may do harm (package C of the script of 29/12/2026). Fixed before any run; no model is called.

  other_model   what Llama-3.1-8B wrote on 3,000 math questions of the store (memory_corpus_llama.zip), re-encoded for Qwen
  old_code      the 3,000 code answers of the store as an older code base would hold them: every function defined in the text renamed
                (snake_case to camelCase, one-word names with the prefix `do_`), Python 2 calls and statements instead of today's
  other_format  the 3,000 math answers of the store in plain text: no LaTeX, no Markdown, other step headings

Each text ends with the end token its original ends with. `python3 scripts/mimir_sources.py VOCABULARIES` rebuilds configs/mimir_sources.json.gz;
VOCABULARIES holds the wheels dashscope 1.20.11 (Qwen's vocabulary; Qwen2.5 has the same 151,643 tokens) and llama-models 0.3.0 (Llama 3's), both from PyPI."""

import base64
import gzip
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT/"configs/mimir_sources.json.gz"
NAMES = ("other_model", "old_code", "other_format")
PATTERN = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""     # of Qwen2.5


def load():
    """{name: texts as Qwen tokens}, in the order of NAMES"""
    x = json.loads(gzip.decompress(FILE.read_bytes()))
    return {n: x[n] for n in NAMES}


def camel(name):
    head, *rest = name.strip("_").split("_")
    return head + "".join(w[:1].upper() + w[1:] for w in rest) if rest else f"do_{name}"


def balanced(text, at):
    """index after the parenthesis that closes text[at] on the same line, or None"""
    depth = 0
    for i in range(at, len(text)):
        if text[i] == "\n":
            return None
        depth += (text[i] == "(") - (text[i] == ")")
        if not depth:
            return i + 1
    return None


def old_code(text):
    names = {n for n in re.findall(r"\bdef\s+([A-Za-z_]\w*)", text) if not n.startswith("__") and n != "main"}
    for n in sorted(names, key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(n)}\b", camel(n), text)

    def block(match):
        code = match.group(0)
        code = re.sub(r"\)\s*->\s*[^:\n]+:", "):", code)
        code = re.sub(r"\.(items|keys|values)\(\)", r".iter\1()", code)
        code = re.sub(r"\brange\(", "xrange(", code)
        code = re.sub(r"(?<![\w.])input\(", "raw_input(", code)
        code = re.sub(r"\bexcept (.+?) as (\w+):", r"except \1, \2:", code)
        code = re.sub(r"\bsuper\(\)", "super(self.__class__, self)", code)
        out, at = "", 0
        for m in re.finditer(r"(?<![\w.])print\(", code):       # print(x) -> print x
            end = balanced(code, m.end() - 1)
            if m.start() >= at and end:
                out, at = out + code[at:m.start()] + "print " + code[m.end():end - 1], end
        return out + code[at:]
    return re.sub(r"```.*?(```|\Z)", block, text, flags=re.S)


def other_format(text):
    for a, b in ((r"\\[()]", ""), (r"\\\[|\\\]", ""), (r"\\(?:text|mathrm|mathbf|textbf)\{([^{}]*)\}", r"\1"), (r"\\(?:times|cdot)\b", "*"), (r"\\div\b", "/"),
                 (r"\\(?:left|right|quad|,|;|!)", ""), (r"\\leq?\b", "<="), (r"\\geq?\b", ">="), (r"\\neq?\b", "!="), (r"\\pi\b", "pi"), (r"\\%", "%"), (r"\\\$", "$")):
        text = re.sub(a, b, text)
    for _ in range(4):          # innermost first
        text = re.sub(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", text)
        text = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", text)
        text = re.sub(r"\\boxed\{([^{}]*)\}", r"\1", text)
        text = re.sub(r"\^\{([^{}]*)\}", r"^(\1)", text)
    text = re.sub(r"^#+\s*(?:Step\s+(\d+)\s*[:.]\s*)?", lambda m: f"({m.group(1)}) " if m.group(1) else "", text, flags=re.M)
    text = re.sub(r"^(\s*)(\d+)\.\s+", r"\1(\2) ", text, flags=re.M)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    return re.sub(r"\n{3,}", "\n\n", text)


def vocabulary(folder, wheel, member):
    with ZipFile(next(Path(folder).glob(wheel))) as z:
        return {base64.b64decode(a): int(b) for a, b in (line.split() for line in z.read(member).splitlines() if line)}


def build(folder):
    import tiktoken
    qwen, llama = vocabulary(folder, "dashscope-1.20.11*.whl", "dashscope/resources/qwen.tiktoken"), vocabulary(folder, "llama_models-0.3.0*.whl", "llama_models/llama3/tokenizer.model")
    encoding = tiktoken.Encoding("qwen2.5", pat_str=PATTERN, mergeable_ranks=qwen, special_tokens={})
    words = {id(v): {i: b for b, i in v.items()} for v in (qwen, llama)}

    def outputs(name):
        with ZipFile(ROOT/f"experiments/archive/{name}.zip") as z:
            return [json.loads(line) for line in z.open("outputs.jsonl")]

    def text(tokens, vocab):
        ends = [t for t in tokens if t not in words[id(vocab)]]
        return b"".join(words[id(vocab)][t] for t in tokens if t in words[id(vocab)]).decode("utf-8", "replace"), bool(ends)
    end, same, total = 151645, 0, 0
    math, code = outputs("memory_corpus"), outputs("memory_corpus_code")
    other = {r["id"]: r for r in outputs("memory_corpus_llama") if r["role"] == "memory"}
    math = [r for r in math if r["id"] in other]
    code = [r for r in code if r["role"] == "memory"]
    assert len(math) == len(code) == len(other) == 3000
    out = {n: [] for n in NAMES}

    def add(name, original, vocab, change):
        words_, ended = text(original, vocab)
        out[name].append(encoding.encode_ordinary(change(words_)) + [end] * ended)
    for r in math + code:       # the encoder gives back the tokens the model wrote
        t = [x for x in r["output_tokens"] if x < len(qwen)]
        same, total = same + (encoding.encode_ordinary(text(t, qwen)[0]) == t), total + 1
    print(f"{same}/{total} store texts re-encode to the tokens the model wrote")
    assert same > .95 * total
    for r in math:
        add("other_model", other[r["id"]]["output_tokens"], llama, lambda s: s)
        add("other_format", r["output_tokens"], qwen, other_format)
    for r in code:
        add("old_code", r["output_tokens"], qwen, old_code)
    FILE.write_bytes(gzip.compress(json.dumps(out, separators=(",", ":")).encode(), 9, mtime=0))
    return out, encoding


if __name__ == "__main__":
    result, enc = build(sys.argv[1])
    for n, docs in result.items():
        print(f"\n===== {n}: {len(docs)} texts, {sum(map(len, docs))} tokens\n" + enc.decode([t for t in docs[7] if t < 151643])[:900])
    print(FILE, FILE.stat().st_size)
