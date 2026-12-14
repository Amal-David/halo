"""Select candidate training rows by static rules before executing their tests remotely."""

import ast
import re

import pyarrow.parquet as pq
from grade import extract
from panel import dump, read, refs, shingles

evals = read("plus.jsonl")
names = {t["entry_point"].casefold().replace("_", "") for t in evals}
prompts = set().union(*(shingles(x["prompt"]) for x in evals))
kept = []
for row in pq.read_table(refs / "mbpp-train.parquet").to_pylist():
    req = row["text"]
    if re.search(
        r"password|unsafe|secret|malware|security|shell |server|network|encrypt|decrypt|credential|tokenizer|weapon",
        req,
        re.IGNORECASE,
    ):
        continue
    try:
        module = ast.parse(row["code"])
        funcs = [f for f in module.body if isinstance(f, ast.FunctionDef)]
        if len(funcs) != 1 or row.get("test_setup_code", "").strip():
            continue
        fn = funcs[0]
        if fn.name.casefold().replace("_", "") in names:
            continue
        code = ast.unparse(module)
        if len(code) > 900 or extract(code, fn.name)[0] is None:
            continue
        tests = row["test_list"] + row["challenge_test_list"]
        if (
            not all(
                t.strip().startswith("assert ") and fn.name + "(" in t for t in tests
            )
            or len(tests) < 3
        ):
            continue
        if (shingles(code) | shingles(req)) & prompts:
            continue
        kept.append(
            {
                "id": f"mbpp/{row['task_id']}",
                "spec": req,
                "code": code,
                "tests": tests,
                "function": fn.name,
            }
        )
    except (ValueError, SyntaxError):
        continue
dump("train_candidates.json", kept)
dump("train_tests.json", [(r["id"], r["code"], "\n".join(r["tests"])) for r in kept])
print("candidates", len(kept))
