"""Detect the first differing output token."""


def first_difference(a, b):
    for i, (one, two) in enumerate(zip(a, b)):
        if one != two:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))
