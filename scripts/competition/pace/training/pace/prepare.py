"""Build training-only prompts and separate verification records from the prior MBPP training split."""

import ast
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parent
parent = root.parent


def get(file):
    return json.loads((parent / file).read_text())


def grams(text):
    seq = re.findall(r"\w+", text.casefold())
    return {" ".join(seq[j : j + 13]) for j in range(len(seq) - 12)}


def run():
    rng = random.Random(33281)
    selected = get("train_manifest.json")["ids"]
    problems = {x["id"]: x for x in get("train_candidates.json") if x["id"] in selected}
    assert (
        len(problems) == len(selected) == 256
        and not set(selected) & get("holdout-tests.json").keys()
    )
    prompts = []
    checks = {}

    def add(key, kind, messages, **checker):
        assert key not in checks
        prompts.append(
            {
                "key": key,
                "kind": kind,
                "messages": [
                    {"role": ("user" if i % 2 == 0 else "assistant"), "content": s}
                    for i, s in enumerate(messages)
                ],
            }
        )
        checks[key] = checker

    trace = []
    for i, key in enumerate(selected):
        r = problems[key]
        fn = r["function"]
        definition = next(
            n for n in ast.parse(r["code"]).body if isinstance(n, ast.FunctionDef)
        )
        signature = f"def {fn}({ast.unparse(definition.args)}):"
        request = r["spec"] + "\n" + signature + "\nExample usage: " + r["tests"][0]
        instruction = [
            "Give only a Python code block with the working implementation and imports.",
            "Please implement this in Python. Return the code and nothing else.",
            "Use a single fenced code block. Omit the example calls.",
        ][i % 3]
        add(
            key, "implement", [request + "\n" + instruction], entry=fn, tests=r["tests"]
        )
        for test in r["tests"][1:]:
            try:
                expr = ast.parse(test).body[0].test
                if (
                    not isinstance(expr, ast.Compare)
                    or len(expr.ops) != 1
                    or not isinstance(expr.ops[0], ast.Eq)
                ):
                    continue
                if (
                    not isinstance(expr.left, ast.Call)
                    or not isinstance(expr.left.func, ast.Name)
                    or expr.left.func.id != fn
                ):
                    continue
                expected = ast.literal_eval(expr.comparators[0])
                if isinstance(expected, float) or len(repr(expected)) > 96:
                    continue
                # A set's repr varies by process. Keep its declared element order.
                target = ast.unparse(expr.comparators[0]) if isinstance(expected, set) else repr(expected)
                trace.append((key, r["code"], ast.unparse(expr.left), target))
                break
            except (ValueError, SyntaxError, AttributeError):
                continue
    rng.shuffle(trace)
    for key, code, call, expected in trace[:144]:
        add(
            "read/" + key,
            "predict",
            [
                "Predict the result of the call at the bottom. Use a Python literal alone, with quotes for string values.\n\n"
                + code
                + "\n\n"
                + call
            ],
            literal=expected,
        )
    for i in range(80):
        codes = rng.sample(
            [
                "bay",
                "arch",
                "key",
                "cove",
                "dune",
                "dock",
                "pine",
                "mist",
                "sun",
                "oak",
                "lake",
                "fern",
                "clay",
                "cloud",
            ],
            5,
        )
        v = rng.sample(range(10, 93), 5)
        a, b, c = sorted(rng.sample(range(5), 3))
        order = " ".join(codes)
        if i % 2:
            first = "List these station names in uppercase, one per line. " + order
            previous = "\n".join(s.upper() for s in codes)
            next_q = f"Keep the order, remove {codes[a].upper()} and {codes[c].upper()}, and append the suffix -{v[b]} to each remaining name. Use the same one-per-line format."
            gold = "\n".join(
                s.upper() + "-" + str(v[b])
                for j, s in enumerate(codes)
                if j not in (a, c)
            )
        else:
            first = (
                "Convert these shelf quantities to a single JSON object. "
                + ", ".join(f"{s} {n}" for s, n in zip(codes, v, strict=True))
            )
            mapping = dict(zip(codes, v, strict=True))
            previous = json.dumps(mapping)
            next_q = f"Remove the {codes[c]} entry. Move {a + 1} units from {codes[b]} to {codes[a]}. Keep every other quantity the same. Output the revised JSON alone."
            del mapping[codes[c]]
            mapping[codes[b]] -= a + 1
            mapping[codes[a]] += a + 1
            gold = json.dumps(mapping)
        add("revise/" + str(i), "revise", [first, previous, next_q], gold=gold)
    rng.shuffle(prompts)
    evaluation = [
        q["messages"][-1]["content"]
        for f in ("prompts.json", "holdout-prompts.json", "crux-prompts.json")
        for q in get(f)
    ]
    held = set().union(*(grams(t) for t in evaluation))
    training = set().union(
        *(grams(m["content"]) for p in prompts for m in p["messages"])
    )
    assert not (training & held)
    for name, data in (
        ("teacher_inputs", prompts),
        ("teacher_keys", checks),
        ("excluded", sorted(hashlib.sha256(g.encode()).hexdigest() for g in held)),
    ):
        (root / f"{name}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2)
        )
    print(Counter(x["kind"] for x in prompts), len(held))


if __name__ == "__main__":
    run()
