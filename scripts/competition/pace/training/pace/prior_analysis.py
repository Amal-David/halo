"""Summarize paired pass@1 outcomes. Never execute model output on the host."""

import ast
import math


def literal(answer, expected):
    try:
        value = ast.literal_eval(answer.strip())
    except (ValueError, TypeError, SyntaxError, OverflowError, RecursionError):
        return False
    return type(value) is type(expected) and value == expected


def compare(reference, trial):
    gains = [k for k, v in trial.items() if v == "pass" and reference[k] != "pass"]
    losses = [k for k, v in trial.items() if v != "pass" and reference[k] == "pass"]
    n = len(gains) + len(losses)
    p = min(
        1.0,
        2
        * sum(math.comb(n, k) for k in range(min(len(gains), len(losses)) + 1))
        / 2**n,
    )
    return {
        "gain": len(gains),
        "loss": len(losses),
        "paired_delta_pp": 100 * (len(gains) - len(losses)) / len(reference),
        "p_two_sided": p,
        "gains": gains,
        "losses": losses,
        "cutoffs_recovered": sum(reference[k] == "cutoff" for k in gains),
        "new_cutoffs": sum(trial[k] == "cutoff" for k in losses),
    }
