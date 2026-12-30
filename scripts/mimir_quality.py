"""Package D: is an output right, and which token does FP32 choose where an output leaves the target's.

Reference answers and tests: configs/holdout_gold.json.gz, one entry per holdout prompt, taken from the original repositories (openai/human-eval,
google-research/mbpp, openai/grade-school-math, MATH-500 in openai/prm800k). Every question or test was found in the prompt it belongs to.

  gsm8k      the last \\boxed{}, else from the last sentence with a number: its last number that is not in the question, else its last number; equal as a number
  math500    the last \\boxed{}, else the last formula, else a number as for gsm8k; equal after the usual clean-up of LaTeX, or equal in value
  humaneval  the first code block that defines the function, after the imports of the prompt; the original tests must pass
  mbpp       the same, with the three tests of the prompt
From a code block only imports, definitions and assignments run, so the examples and asserts a model adds decide nothing. Each program runs in a
process of its own: 10 s, 4 GB, an empty folder, no arguments of ours. An output cut at the length limit is graded like any other.

FP32: the target does not fit two T4 in FP32, so its layers are read from the checkpoint one at a time and every prefix passes through each."""

import ast
import gzip
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT/"configs/holdout_gold.json.gz"
SECONDS, MEMORY = 10, 4 << 30


def gold():
    return json.loads(gzip.decompress(GOLD.read_bytes()))


# ---- answers of math questions
def braces(text, at):
    """what stands between text[at] == "{" and its partner, or None"""
    depth = 0
    for i in range(at, len(text)):
        depth += (text[i] == "{") - (text[i] == "}")
        if not depth:
            return text[at + 1:i]
    return None


def boxed(text):
    for m in reversed(list(re.finditer(r"\\(?:boxed|fbox)\s*\{", text))):
        inside = braces(text, m.end() - 1)
        if inside is not None:
            return inside.strip()
    return None


NUMBER = r"-?\d[\d,]*(?:\.\d+)?(?:/\d+)?"


def extract(dataset, text, question=""):
    """the answer an output gives, or None"""
    found = boxed(text)
    if found:
        return found
    if dataset == "math500":
        formulas = re.findall(r"\\\((.+?)\\\)|\\\[(.+?)\\\]|\$\$(.+?)\$\$|\$([^$]+?)\$", text, flags=re.S)
        if formulas:
            last = next(x for x in formulas[-1] if x).strip().rstrip(".")
            return last.split("=")[-1].strip() if last.count("=") else last
    given = {n.replace(",", "") for n in re.findall(NUMBER, question)}
    for sentence in reversed(re.split(r"(?<=[.!?:])\s+|\n+", text)):
        numbers = [n.rstrip(",") for n in re.findall(NUMBER, sentence)]
        if numbers and not re.fullmatch(r"\W*\d+\W*", sentence):         # "3." alone numbers a list
            new = [n for n in numbers if n.replace(",", "") not in given]
            return (new or numbers)[-1]
    return None


def clean(s):
    s = s.replace("\n", "").replace("\\!", "").replace("{,}", ",").replace("\\ ", " ").replace("tfrac", "frac").replace("dfrac", "frac").replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\^\{?\\circ\}?|\\degree", "", s)
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "").replace("\\,", "").replace("\\;", "").replace("\\:", "")
    s = re.sub(r"\\(?:text|textbf|mathrm|mbox)\s*\{([^{}]*)\}", lambda m: "" if re.fullmatch(r"\s*(?:cm|m|km|ft|feet|inches|units?|square units|degrees|dollars|cents|minutes|hours|seconds|days|mph|miles)(?:\^\d)?\s*", m.group(1)) else m.group(1), s)
    s = re.sub(r"\\frac\s*(\d)\s*(\d)(?!\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt\s*(\w)", r"\\sqrt{\1}", s)
    s = re.sub(r"^([-\d.,\s]*\d)\s*[a-zA-Z]{3,}(?:[\s/]+[a-zA-Z]+)*$", r"\1", s)       # 4 inches/second
    s = re.sub(r"\s+", "", s).strip(".")
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    s = re.sub(r"^[a-zA-Z](?:\([a-zA-Z]\))?=", "", s)           # x = 5
    s = re.sub(r"^\\?\{?(-?)\.(\d)", r"\g<1>0.\2", s)
    s = re.sub(r"^(-?\d+)/(\d+)$", r"\\frac{\1}{\2}", s)
    s = re.sub(r"^(-?\d+)\.0+$", r"\1", s)
    return re.sub(r"(?<=[\dA-Za-z])_\{?(\d+)\}?$", r"_\1", s)


def value(s):
    """a number behind a cleaned answer, or None: digits, fractions, roots, pi, + - * / and powers only"""
    for _ in range(4):
        s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", s)
        s = re.sub(r"\\sqrt\[(\d+)\]\{([^{}]*)\}", r"((\2)**(1/\1))", s)
        s = re.sub(r"\\sqrt\{([^{}]*)\}", r"((\1)**0.5)", s)
        s = re.sub(r"\^\{([^{}]*)\}", r"**(\1)", s)
    s = s.replace("^", "**").replace("\\cdot", "*").replace("\\times", "*").replace("\\pi", "(P)").replace("π", "(P)")
    s = re.sub(r"(?<=[\d)])(?=\()|(?<=\))(?=\d)", "*", s)
    if not re.fullmatch(r"[\d.+\-*/()P]+", s) or not re.search(r"\d|P", s) or len(s) > 200:
        return None

    def walk(n):
        if isinstance(n, ast.Expression):
            return walk(n.body)
        if isinstance(n, ast.Constant):
            return float(n.value)
        if isinstance(n, ast.Name) and n.id == "P":
            return math.pi
        if isinstance(n, ast.UnaryOp):
            return -walk(n.operand) if isinstance(n.op, ast.USub) else walk(n.operand)
        if isinstance(n, ast.BinOp):
            a, b = walk(n.left), walk(n.right)
            if isinstance(n.op, ast.Pow) and (abs(b) > 100 or abs(a) > 1e6):
                raise ValueError
            return {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b, ast.Div: lambda: a / b, ast.Pow: lambda: a ** b}[type(n.op)]()
        raise ValueError
    try:
        out = walk(ast.parse(s, mode="eval"))
        return out if isinstance(out, float) and math.isfinite(out) else None
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, KeyError, TypeError):
        return None


def parts(s):
    """the pieces of a tuple, interval or list, or None"""
    inner = s[1:-1] if s[:1] in "([" and s[-1:] in ")]" else s if "," in s else None
    if inner is None or "," not in inner:
        return None
    out, depth, at = [], 0, 0
    for i, c in enumerate(inner):
        depth += (c in "([{") - (c in ")]}")
        if c == "," and not depth:
            out, at = out + [inner[at:i]], i + 1
    return out + [inner[at:]] if out else None


def same_answer(given, wanted):
    if given is None:
        return False
    a, b = clean(given), clean(wanted)
    if a == b or a.strip("()") == b.strip("()") and "," not in a:
        return True
    x, y = value(a), value(b)
    if x is not None and y is not None:
        return x == y if x.is_integer() and y.is_integer() else abs(x - y) <= 1e-9 * max(1., abs(y))
    p, q = parts(a), parts(b)
    if p and q and len(p) == len(q) and (a[0] not in "([" or b[0] not in "([" or (a[0], a[-1]) == (b[0], b[-1])):
        return all(same_answer(u, v) for u, v in zip(p, q))
    return False


# ---- programs
def blocks(text):
    found = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", text, flags=re.S | re.I)
    return found or [text]


def definitions(code):
    """imports, definitions and assignments of a program; None when it does not parse"""
    try:
        body = ast.parse(code).body
    except (SyntaxError, ValueError):
        return None
    keep = [n for n in body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign))]
    return ast.unparse(ast.Module(keep, []))


def program(dataset, text, g):
    """(the code an output offers, the whole test program) or (code or None, None) when nothing can run"""
    if dataset == "humaneval":
        name, head, tests = g["entry"], "\n".join(re.findall(r"^(?:from|import) .+$", g["prompt"], flags=re.M)), f"{g['test']}\ncheck({g['entry']})"
        if (helpers := definitions(g["prompt"] + "    pass\n")) and helpers.count("def ") > 1:
            head = helpers                          # some prompts give a helper before the function
    else:
        defined = {n.name for n in ast.walk(ast.parse(g["reference"])) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        called = [n.func.id for t in g["tests"] for n in ast.walk(ast.parse(t)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
        name, head, tests = next(c for c in called if c in defined), g["setup"], "\n".join(g["tests"])
    code = next((b for b in blocks(text) if re.search(rf"^\s*(?:async\s+)?def\s+{re.escape(name)}\b", b, flags=re.M)), None)
    body = definitions(code) if code else None
    return code, None if body is None else f"{head}\n{body}\n{tests}\nprint('all tests passed')\n"


def passes(source):
    limit = "import resource as r\n" + f"r.setrlimit(r.RLIMIT_AS, ({MEMORY}, {MEMORY}))\nr.setrlimit(r.RLIMIT_CPU, ({SECONDS}, {SECONDS}))\ndel r\n"
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder)/"answer.py").write_text(limit + source)
        try:
            run = subprocess.run([sys.executable, "-I", "answer.py"], cwd=folder, env=dict(PATH="/usr/bin:/bin"), stdin=subprocess.DEVNULL, capture_output=True, timeout=SECONDS + 5)
        except subprocess.TimeoutExpired:
            return False
    return run.returncode == 0 and run.stdout.rstrip().endswith(b"all tests passed")


def grade(dataset, text, g):
    """(what was extracted, right or wrong)"""
    if dataset in ("gsm8k", "math500"):
        answer = extract(dataset, text, g["question"])
        return answer, same_answer(answer, g["answer"])
    code, source = program(dataset, text, g)
    return code, bool(source) and passes(source)


# ---- FP32
def fp32_logits(model, folder, prefixes):
    """Last-position logits of the checkpoint in `folder`, in FP32, for every prefix. `model`: the loaded FP16 model, for its classes, configuration and device."""
    import torch
    from safetensors import safe_open
    index = Path(folder)/"model.safetensors.index.json"
    where = json.loads(index.read_text())["weight_map"] if index.is_file() else None

    def tensors(names):
        out, files = {}, {}
        for n in names:
            files.setdefault(where[n] if where else "model.safetensors", []).append(n)
        for f, group in files.items():
            with safe_open(Path(folder)/f, "pt") as z:
                out |= {n: z.get_tensor(n).to(torch.float32) for n in group}
        return out
    core, device = model.model, model.model.embed_tokens.weight.device
    embed = "model.embed_tokens.weight"
    table = tensors([embed])[embed]
    states = [table[torch.tensor(list(p))][None] for p in prefixes]      # embeddings and head stay on the CPU: 2 GB each in FP32
    if device.type == "cuda":
        torch.cuda.empty_cache()
    rotary = type(core.rotary_emb)(config=model.config).to(device)
    layer = type(core.layers[0])(model.config, 0).to(device, torch.float32).eval()
    own = list(layer.state_dict())
    for i in range(model.config.num_hidden_layers):
        head = f"model.layers.{i}."
        layer.load_state_dict({n[len(head):]: t for n, t in tensors([head + n for n in own]).items()})
        for k, x in enumerate(states):
            x = x.to(device)
            n = x.shape[1]
            positions = torch.arange(n, device=device)[None]
            mask = torch.full((n, n), torch.finfo(torch.float32).min, device=device).triu(1)[None, None]
            out = layer(x, attention_mask=mask, position_ids=positions, position_embeddings=rotary(x, positions), cache_position=positions[0])
            states[k] = (out[0] if isinstance(out, tuple) else out).cpu()
    norm = type(core.norm)(model.config.hidden_size, eps=model.config.rms_norm_eps).to(torch.float32)
    norm.load_state_dict({"weight": tensors(["model.norm.weight"])["model.norm.weight"]})
    head = table if model.config.tie_word_embeddings else tensors(["lm_head.weight"])["lm_head.weight"]
    return [norm(x[:, -1:])[0, 0] @ head.T for x in states]


def divergences(model, folder, places):
    """places: dicts with prompt (id), arm, position, prefix, reference_token, other_token. Adds both logits in FP16 and FP32 and FP32's own choice."""
    import torch
    out = []
    if not places:
        return out
    device = model.model.embed_tokens.weight.device
    exact = fp32_logits(model, folder, [p["prefix"] for p in places])
    for p, full in zip(places, exact, strict=True):
        half = model(torch.tensor([list(p["prefix"])], device=device), use_cache=False, logits_to_keep=1).logits[0, -1].float().cpu()
        a, b = p["reference_token"], p["other_token"]
        out.append({k: v for k, v in p.items() if k != "prefix"} | dict(reference_fp16=float(half[a]), other_fp16=float(half[b]), reference_fp32=float(full[a]), other_fp32=float(full[b]),
                                                                       fp16_choice=int(half.argmax()), fp32_choice=int(full.argmax())))
    return out
