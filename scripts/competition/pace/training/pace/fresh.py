"""Freeze fresh confirmation tasks before seeing any new checkpoint."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import modal

if modal.is_local():
    import holdout


from grade import app as grade_app
from grade import run
from prepare import grams

app = modal.App("halo-pace-new-checks")
app.include(grade_app)
root = Path(__file__).resolve().parent


def changes():
    cases = [
        (
            "tide",
            "xs",
            "sorted(xs)",
            [
                ("crop the first two entries from the sorted result", "sorted(xs)[2:]"),
                (
                    "crop the final two entries from the sorted result",
                    "sorted(xs)[:-2]",
                ),
            ],
            [[], [2], [3, 2, 0, 1], [1, 2, 1, 1, 3]],
        ),
        (
            "tokens",
            "text",
            "text.split()",
            [
                (
                    "remove every word ending in a digit",
                    "[w for w in text.split() if not w[-1].isdigit()]",
                ),
                (
                    "remove every word starting with a digit",
                    "[w for w in text.split() if not w[0].isdigit()]",
                ),
            ],
            ["", "A3 7S 6 x", "a   b7", "1b2 bd c"],
        ),
        (
            "invoice",
            "xs",
            "sum(xs)",
            [
                (
                    "reduce each nonnegative amount by 3 without going below zero, leaving negatives intact",
                    "sum(max(0,n-3) if n>=0 else n for n in xs)",
                ),
                (
                    "increase each negative amount by 3 without crossing zero, leaving nonnegatives intact",
                    "sum(min(0,n+3) if n<0 else n for n in xs)",
                ),
            ],
            [[], [-2, 1, 5, -8], [7], [-5, 0, -1]],
        ),
        (
            "shelves",
            "xs",
            "[x for x in xs if x]",
            [
                (
                    "keep the nonempty values but retain only their first occurrences in input order",
                    "list(dict.fromkeys(filter(bool,xs)))",
                ),
                (
                    "keep the nonempty values but retain only their last occurrences in input order",
                    "list(dict.fromkeys(filter(bool,xs[::-1])))[::-1]",
                ),
            ],
            [[], ["a", "b", "a", ""], ["", "x"], ["a", "b", "c", "a", "b"]],
        ),
        (
            "label",
            "text",
            "text.lower()",
            [
                (
                    "lowercase only the part before the first slash, or the entire string if there is no slash",
                    "text.partition('/')[0].lower()+''.join(text.partition('/')[1:])",
                ),
                (
                    "lowercase only the part after the last slash, or the entire string if there is no slash",
                    "''.join(text.rpartition('/')[:2])+text.rpartition('/')[2].lower()",
                ),
            ],
            ["", "ONE", "A/B/C", "T/S", "/GG/"],
        ),
        (
            "ranges",
            "xs",
            "[x for x in xs if x>0]",
            [
                (
                    "return zero-based positions of positive values which immediately follow a zero",
                    "[i for i in range(1,len(xs)) if xs[i]>0 and xs[i-1]==0]",
                ),
                (
                    "return zero-based positions of positive values which immediately precede a zero",
                    "[i for i in range(len(xs)-1) if xs[i]>0 and xs[i+1]==0]",
                ),
            ],
            [[], [0, 1, -1, 0, 3, 5, 0], [5, 0, 5], [0]],
        ),
        (
            "edges",
            "xs",
            "list(zip(xs,xs[1:]))",
            [
                (
                    "keep pairs where the right value exceeds the left by at least two",
                    "[(a,b) for a,b in zip(xs,xs[1:]) if b-a>=2]",
                ),
                (
                    "keep pairs where the left value exceeds the right by at least two",
                    "[(a,b) for a,b in zip(xs,xs[1:]) if a-b>=2]",
                ),
            ],
            [[], [1], [1, 2, 4, 1], [3, 1, 3, 3]],
        ),
        (
            "mask",
            "text",
            "text.replace('a','*')",
            [
                (
                    "replace only the first lowercase a with a star",
                    "text.replace('a','*',1)",
                ),
                (
                    "replace only the last lowercase a with a star",
                    "text[::-1].replace('a','*',1)[::-1]",
                ),
            ],
            ["", "abcabc", "bbb", "Acaa"],
        ),
        (
            "board",
            "items",
            "dict(items)",
            [
                (
                    "return a dict containing the lowest value seen for every key",
                    "{k:min(v for name,v in items if name==k) for k,_ in items}",
                ),
                (
                    "return a dict containing the highest value seen for every key",
                    "{k:max(v for name,v in items if name==k) for k,_ in items}",
                ),
            ],
            [
                [],
                [("a", 3), ("a", 2), ("b", -3)],
                [("a", 1), ("b", 0), ("a", 9)],
                [("a", 7)],
            ],
        ),
        (
            "meter",
            "xs",
            "[abs(n) for n in xs]",
            [
                (
                    "return absolute values only for elements at even zero-based indices",
                    "[abs(n) for n in xs[::2]]",
                ),
                (
                    "return absolute values only for elements at odd zero-based indices",
                    "[abs(n) for n in xs[1::2]]",
                ),
            ],
            [[], [3], [-2, 9, -3, 5], [0, -5, 8]],
        ),
        (
            "bins",
            "xs",
            "[xs[i:i+3] for i in range(0,len(xs),3)]",
            [
                (
                    "discard the trailing group if it is short",
                    "[xs[i:i+3] for i in range(0,len(xs)-2,3)]",
                ),
                (
                    "prepend zeros to the trailing group if it is short, making it length three",
                    "[[0]*(3-len(xs[i:i+3]))+xs[i:i+3] for i in range(0,len(xs),3)]",
                ),
            ],
            [[], [1], [1, 2, 3], [1, 2, 3, 4, 5]],
        ),
        (
            "heights",
            "xs",
            "max(xs, default=None)",
            [
                (
                    "return the index of the earliest maximum, or None if empty",
                    "xs.index(max(xs)) if xs else None",
                ),
                (
                    "return the index of the latest maximum, or None if empty",
                    "len(xs)-1-xs[::-1].index(max(xs)) if xs else None",
                ),
            ],
            [[], [9], [3, 1, 3], [5, 6, 6, 6, 1]],
        ),
    ]
    for fn, arg, old, twins, inputs in cases:
        prefix = f"def {fn}({arg}):\n    return "
        checks = []
        for side, (spec, expr) in enumerate(twins):
            # Only the fixed arithmetic and string expressions authored above are evaluated here.
            oracle = eval("lambda " + arg + ": " + expr)
            values = [oracle(x) for x in inputs]
            checks.append(values)
            tests = "\n".join(
                f"assert {fn}({x!r}) == {y!r}"
                for x, y in zip(inputs, values, strict=True)
            )
            turns = [
                f"Show this one-line Python function as code: {fn}({arg}) returns {old}.",
                "```python\n" + prefix + old + "\n```",
                f"Revise that function to {spec}. Keep its signature. Reply with one Python code block, no prose.",
            ]
            yield {
                "id": f"edit/{fn}/{side}",
                "messages": [
                    {"role": "user" if i != 1 else "assistant", "content": v}
                    for i, v in enumerate(turns)
                ],
                "tests": tests,
                "code": prefix + expr,
                "entry": fn,
            }
        assert checks[0] != checks[1]


@app.local_entrypoint()
def main():

    source = root.parent / "refs/mbpp-validation.parquet"
    rows, dropped = holdout.candidates(source)
    assert len(rows) + sum(dropped.values()) == 90
    assert all(511 <= int(row["id"].split("/")[1]) <= 600 for row in rows)
    rows += list(changes())
    assert len({r["id"] for r in rows}) == len(rows)
    result = run.remote([(r["id"], r["code"], r["tests"]) for r in rows])
    kept = [r for r in rows if result[r["id"]] == "pass"]
    assert sum(r["id"].startswith("edit/") for r in kept) == 24
    requests = [{"id": r["id"], "messages": r["messages"]} for r in kept]
    tests = {r["id"]: {"entry": r["entry"], "tests": r["tests"]} for r in kept}
    held = {
        hashlib.sha256(g.encode()).hexdigest()
        for r in requests
        for m in r["messages"]
        for g in grams(m["content"])
    }
    held.update(json.loads((root / "excluded.json").read_text()))
    for filename, values in [
        ("fresh", requests),
        ("fresh-tests", tests),
        ("holdout-hashes", sorted(held)),
    ]:
        (root / (filename + ".json")).write_text(
            json.dumps(values, ensure_ascii=False, indent=2)
        )
    info = {
        "validation_removed": dropped,
        "reference_results": dict(Counter(result.values())),
        "fresh_tasks": len(kept),
        "source_sha": hashlib.sha256(source.read_bytes()).hexdigest(),
        "prompt_sha": hashlib.sha256((root / "fresh.json").read_bytes()).hexdigest(),
    }
    (root / "fresh-plan.json").write_text(json.dumps(info, indent=2))
    print(info)
