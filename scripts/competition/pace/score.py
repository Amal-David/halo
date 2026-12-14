"""Regrade all three sampling seeds from one scored model in a disposable CPU sandbox."""

import ast
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean

from checks import extract, literal, references, run, score

root = Path(__file__).resolve().parent


def load(name):
    return json.loads((root / name).read_bytes())


def main(path):
    data = json.loads(Path(path).read_bytes())
    assert (
        hashlib.sha256((root / "joint.json").read_bytes()).hexdigest()
        == data["inputs"]
        == "16d98f5c3f793501929a6e41815e950bfe50426fd7cb29722200b44589b2b112"
    )
    assert set(data["rows"]) == {"seed-37", "seed-43", "seed-71"}
    human = {r["task_id"]: r["entry_point"] for r in map(json.loads, references())}
    mbpp = load("holdout-tests.json")
    fresh = load("fresh-tests.json")
    programs = mbpp | fresh
    exact = load("carry_expected.json")
    crux = load("literal-targets.json")
    groups = {
        "HumanEval+": human,
        "MBPP": mbpp,
        "CRUXEval-O": crux,
        "Revision": exact,
        "Fresh": fresh,
    }
    keys = {k for group in groups.values() for k in group}
    assert len(keys) == 1455
    result = {}
    for seed, records in data["rows"].items():
        assert records.keys() == keys
        grades = {}
        cases = []
        solutions = {}
        for k, r in records.items():
            assert 0 < r["tokens"] <= 512 and r["finish"] in {"length", "stop"}
            text = r["answer"].strip()
            if r["finish"] == "length" or not text:
                grades[k] = "cutoff" if r["finish"] == "length" else "empty"
            elif k in crux:
                grades[k] = (
                    "pass" if literal(text, ast.literal_eval(crux[k])) else "wrong"
                )
            elif k in exact:
                expected = exact[k]
                if isinstance(expected, dict):
                    try:
                        obj = json.loads(text)
                    except ValueError:
                        obj = None
                    ok = obj == expected and type(obj["count"]) is int
                else:
                    ok = text == expected
                grades[k] = "pass" if ok else "wrong"
            else:
                code, reason = extract(
                    text, human[k] if k in human else programs[k]["entry"]
                )
                if code is None:
                    grades[k] = reason
                elif k in human:
                    solutions[k] = code
                else:
                    cases.append((k, code, programs[k]["tests"]))
        grades.update(run(cases))
        grades.update(score(solutions))
        assert grades.keys() == keys
        totals = {
            g: sum(grades[k] == "pass" for k in group) for g, group in groups.items()
        }
        result[seed] = {
            "passed": totals,
            "profile": mean(
                100 * totals[g] / len(group) for g, group in groups.items()
            ),
            "tokens": sum(r["tokens"] for r in records.values()),
            "grades": grades,
        }
    return {"mean": mean(r["profile"] for r in result.values()), "per_seed": result}


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), indent=2))
