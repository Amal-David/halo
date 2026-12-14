"""One verified native answer per request, with stratification fixed independently of evaluation."""

import ast
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import modal
from grade import app as sandbox
from grade import extract, run
from prepare import grams
from prior_analysis import literal

root = Path(__file__).resolve().parent
app = modal.App("halo-pace-selection")
app.include(sandbox)


def load(name):
    return json.loads((root / (name + ".json")).read_text())


def exact(text, expected):
    if not expected.startswith("{"):
        return text.strip() == expected
    try:
        obj = json.loads(text.strip(), object_pairs_hook=list)
    except ValueError:
        return False
    return (
        isinstance(obj, list)
        and all(isinstance(p, tuple) and type(p[1]) is int for p in obj)
        and sorted(obj) == sorted(json.loads(expected).items())
    )


@app.local_entrypoint()
def main():
    data = load("pool-index")
    pool = data["candidates"]
    checks = load("teacher_keys")
    inputs = {x["key"]: x["messages"] for x in load("teacher_inputs")}
    excluded = set(load("holdout-hashes"))
    scores = {}
    submissions = []
    for uid, x in pool.items():
        key = x["key"]
        ans = x["answer"]
        c = checks[key]
        if not x["native"] or not ans.strip():
            scores[uid] = "empty"
        elif any(
            hashlib.sha256(g.encode()).hexdigest() in excluded
            for txt in [m["content"] for m in inputs[key]] + [ans]
            for g in grams(txt)
        ):
            scores[uid] = "overlap"
        elif "entry" in c:
            code, reason = extract(ans, c["entry"])
            if code:
                submissions.append((uid, code, "\n".join(c["tests"])))
            else:
                scores[uid] = reason
        else:
            ok = (
                literal(ans, ast.literal_eval(c["literal"]))
                if "literal" in c
                else exact(ans, c["gold"])
            )
            scores[uid] = "pass" if ok else "wrong"
    scores.update(run.remote(submissions))
    assert scores.keys() == pool.keys()
    (root / "verified.json").write_text(json.dumps(scores, indent=2))
    winners = defaultdict(list)
    for uid in sorted(scores):
        if scores[uid] == "pass":
            winners[pool[uid]["key"]].append(uid)
    groups = defaultdict(list)
    for ids in winners.values():
        shortest = min(ids, key=lambda i: (pool[i]["tokens"], i))
        groups[pool[shortest]["kind"], pool[shortest]["effort"]].append(shortest)
    rng = random.Random(381)
    selected = []
    extra = []
    for kind, quota in (("implement", 96), ("predict", 40), ("revise", 24)):
        for effort in ("high", "none"):
            group = groups[kind, effort]
            rng.shuffle(group)
            selected.extend(group[:quota])
            extra.extend(group[quota:])
    rng.shuffle(extra)
    n = 8 * (min(320, len(winners)) // 8)
    selected = (selected + extra)[:n]
    rng.shuffle(selected)
    assert n >= 192 and n == len(selected) == len({pool[i]["key"] for i in selected})
    stats = {
        "status": dict(Counter(scores.values())),
        "available": len(winners),
        "available_kinds": {k + "_" + e: len(g) for (k, e), g in groups.items()},
        "mix": dict(
            Counter(pool[i]["kind"] + "_" + pool[i]["effort"] for i in selected)
        ),
        "mean_selected": mean(pool[i]["tokens"] for i in selected),
        "mean_all_passed_same_tasks": mean(
            mean(pool[x]["tokens"] for x in winners[pool[i]["key"]]) for i in selected
        ),
    }
    print(stats)
    out = {
        "pool_sha256": data["sha"],
        "stats": stats,
        "records": [
            {
                "uid": i,
                "effort": pool[i]["effort"],
                "messages": inputs[pool[i]["key"]],
                "answer_hash": hashlib.sha256(pool[i]["answer"].encode()).hexdigest(),
            }
            for i in selected
        ],
    }
    (root / "selection.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
