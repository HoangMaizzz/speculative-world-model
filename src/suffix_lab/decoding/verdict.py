"""Greedy speculative verification decisions."""


def until_eos(tokens, eos, include=True):
    for i, token in enumerate(tokens):
        if token in eos:
            return list(tokens[:i+int(include)])
    return list(tokens)


def decide(proposal, top1_with_bonus, eos, remaining):
    if not proposal or remaining < 1 or until_eos(proposal, eos) != list(proposal):
        raise ValueError("Expected a nonempty logical proposal and positive output budget")
    if len(top1_with_bonus) != len(proposal)+1:
        raise ValueError("Verifier must return shifted rows plus a real bonus row")
    a = next((i for i, t in enumerate(proposal) if t != top1_with_bonus[i]), len(proposal))
    rejected = a < len(proposal)
    terminal_draft = a == len(proposal) and proposal[-1] in eos
    extra = None if terminal_draft else top1_with_bonus[a]
    emitted = until_eos(list(proposal[:a])+([] if extra is None else [extra]), eos)[:remaining]
    if not emitted:
        raise AssertionError("Online round made no progress")
    return {"accepted_draft": a, "first_rejection": a if rejected else None,
            "correction": extra if rejected else None, "bonus": extra if not rejected else None,
            "committed_tokens": emitted, "terminated": emitted[-1] in eos}
