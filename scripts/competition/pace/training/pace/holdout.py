"""Freeze a separate MBPP test subset for a budget confirmation. The official MBPP+ suite is never used for scoring."""

import ast
import json
import re
from collections import Counter
from difflib import SequenceMatcher

import pyarrow.parquet as pq
from grade import extract
from panel import normalize, read, root, shingles
from provenance import texts


def candidates(source):

    selected = set(json.loads((root.parent / "train_manifest.json").read_text())["ids"])
    examples = [
        x
        for x in json.loads((root.parent / "train_candidates.json").read_text())
        if x["id"] in selected
    ]
    assert len(examples) == 256
    names = {x["function"].lower().replace("_", "") for x in examples}
    specs = [normalize(x["spec"]) for x in examples]
    src = (
        list(map(json.loads, (root.parent / "train.jsonl").read_text().splitlines()))
        + read("a1.jsonl")
        + read("v2.jsonl")
    )
    grams = set().union(*(shingles(s) for s in texts(src)))
    seen = set()
    rows = []
    dropped = Counter()
    for t in pq.read_table(source).to_pylist():
        key = f"mbpp/{t['task_id']}"
        assert key not in selected
        try:
            tree = ast.parse(t["code"])
        except (SyntaxError, ValueError):
            dropped["syntax"] += 1
            continue
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        if (
            len(functions) != 1
            or any(isinstance(n, ast.ClassDef) for n in tree.body)
            or t["test_setup_code"].strip()
        ):
            dropped["shape"] += 1
            continue
        f = functions[0]
        tests = t["test_list"] + t["challenge_test_list"]
        if len(tests) < 3 or not all(
            s.strip().startswith("assert ") and f.name + "(" in s for s in tests
        ):
            dropped["tests"] += 1
            continue
        if extract(t["code"], f.name)[0] is None or re.search(
            "password|unsafe|security|secret|malware|vulnerab|credential|attack|encrypt|decrypt|weapon|network|server|shell |exploit",
            t["text"],
            re.IGNORECASE,
        ):
            dropped["scope"] += 1
            continue
        desc = normalize(t["text"])
        if (
            desc in seen
            or f.name.lower().replace("_", "") in names
            or (shingles(t["text"]) | shingles(t["code"])) & grams
        ):
            dropped["name_or_gram"] += 1
            continue
        if any(
            SequenceMatcher(None, desc.split(), s.split()).ratio() >= 0.82
            for s in specs
        ):
            dropped["near_request"] += 1
            continue
        seen.add(desc)
        q = (
            "Write a standalone Python function for the following request. Include necessary imports and use one Python code block without tests or commentary.\n\n"
            + t["text"]
            + "\nRequired signature: def "
            + f.name
            + "("
            + ast.unparse(f.args)
            + "):"
        )
        rows.append(
            {
                "id": key,
                "messages": [{"role": "user", "content": q}],
                "entry": f.name,
                "tests": "\n".join(tests),
                "code": t["code"],
            }
        )
    return rows, dict(dropped)
