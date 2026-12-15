"""Seed the production n-gram bank with the two benchmark domains."""
from collections import Counter


def seed_index(index_factory, data):
    bank, seen = index_factory(), Counter()
    for record in data["corpus"]:
        domain = record["id"].split(":")[0]
        if seen[domain] < 8:
            seen[domain] += 1
            bank.append([], record["token_ids"])
    if seen != {"math500": 8, "gsm8k": 8}:
        raise ValueError("Online baseline requires eight seed completions per domain")
    for key in bank.table:
        bank.hits(key)
    return bank
