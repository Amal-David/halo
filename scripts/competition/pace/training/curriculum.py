"""Compact implementation and revision practice from verified MBPP training programs."""

import ast
import hashlib
import json
import random

from panel import dump, normalize, read, root, shingles


def msg(role, text):
    return {"role": role, "content": text}


def main():
    gen = random.Random(13173)
    report = json.loads((root / "oracle.json").read_text())
    candidates = json.loads((root / "train_candidates.json").read_text())
    gen.shuffle(candidates)
    held = read("plusinputs.jsonl")
    test_shingles = set().union(*(shingles(x["prompt"]) for x in held))
    seen = set()
    provenance = []
    rows = []
    for row in candidates:
        if report[row["id"]] != "pass":
            continue
        solution = row["code"]
        if (
            len(solution) > 750
            or "class " in solution
            or "sys." in solution
            or "eval(" in solution
        ):
            continue
        spec = row["spec"].strip()
        if normalize(spec) in seen:
            continue
        fn = row["function"]
        example = row["tests"][0]
        if len(example) > 230:
            continue
        index = len(rows)
        signature = next(
            n for n in ast.parse(solution).body if isinstance(n, ast.FunctionDef)
        )
        statement = f"{spec}\nUse this signature in Python: def {fn}({ast.unparse(signature.args)}).\nExample: {example}"
        instructions = [
            "Reply with one Python code block. Include any necessary imports.",
            "Please give me just the working implementation in a python fence.",
            "Return only Python source, without Markdown.",
        ]
        fmt = index % 3
        content = solution if fmt == 2 else "```python\n" + solution + "\n```"
        if index < 192:
            msgs = [
                msg("user", statement + "\n" + instructions[fmt]),
                msg("assistant", content),
            ]
        elif index < 224:
            follow = "Now show me only the function signature, including the final colon, as a single line without any Markdown."
            answer = f"def {fn}({ast.unparse(signature.args)}):"
            msgs = [
                msg("user", statement + "\n" + instructions[fmt]),
                msg("assistant", content),
                msg("user", follow),
                msg("assistant", answer),
            ]
        else:
            ask = (
                "Before implementing this, reply only with the name of the requested function.\n"
                + statement
            )
            msgs = [
                msg("user", ask),
                msg("assistant", fn),
                msg("user", "Implement it now. " + instructions[fmt]),
                msg("assistant", content),
            ]
        if any(test_shingles & shingles(m["content"]) for m in msgs):
            continue
        rows.append({"messages": msgs})
        seen.add(normalize(spec))
        provenance.append(row["id"])
        if len(rows) == 256:
            break
    assert len(rows) == len(set(provenance)) == 256
    path = root / "train.jsonl"
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    dump(
        "train_manifest.json",
        {
            "source": "google-research-datasets/mbpp",
            "revision": "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
            "split": "full/train",
            "license": "CC-BY-4.0",
            "selection_seed": 13173,
            "ids": provenance,
            "train_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "two_turn": 64,
            "rows": len(rows),
            "exact_humaneval_entrypoint_intersection": len(
                {r["function"] for r in candidates if r["id"] in provenance}
                & {t["entry_point"] for t in held}
            ),
            "shared_humaneval_13_word_shingles": 0,
        },
    )
    print(len(rows), max(len(str(x)) for x in rows))


if __name__ == "__main__":
    main()
