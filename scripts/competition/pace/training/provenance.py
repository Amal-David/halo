"""Check input separation, training provenance, hash consistency and merge integrity."""

import hashlib
import json
from pathlib import Path

from panel import dump, normalize, read, root, shingles


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def texts(data):
    for row in data:
        for message in row["messages"]:
            for field in ["content", "reasoning_content", "tool_calls"]:
                value = message.get(field)
                if value:
                    yield (
                        value
                        if isinstance(value, str)
                        else json.dumps(value, ensure_ascii=False, sort_keys=True)
                    )


def overlap(dataset, evals):
    passages = list(texts(dataset))
    grams = set().union(*(shingles(v) for v in passages))
    norm = set(map(normalize, passages))
    return {
        name: {
            "exact": sum(normalize(text) in norm for text in seq),
            "shared_13gram": sum(bool(shingles(text) & grams) for text in seq),
        }
        for name, seq in evals.items()
    }


def main():
    train = list(map(json.loads, (root / "train.jsonl").read_text().splitlines()))
    peer = read("a1.jsonl") + read("v2.jsonl")
    manifest = json.loads((root / "train_manifest.json").read_text())
    control = json.loads((root / "oracle.json").read_text())
    assert len(train) == 256 and sha(root / "train.jsonl") == manifest["train_sha256"]
    assert all(control[k] == "pass" for k in manifest["ids"])
    cand = {
        t["id"]: t for t in json.loads((root / "train_candidates.json").read_text())
    }
    he = read("plusinputs.jsonl")
    crux = read("crux.jsonl")
    turns = [
        p
        for p in json.loads((root / "prompts.json").read_text())
        if p["id"].startswith("carry/")
    ]
    inputs = {
        "HumanEval": [p["prompt"] for p in he],
        "CRUXEval": [p["code"] for p in crux],
        "revisions": [" ".join(m["content"] for m in p["messages"]) for p in turns],
    }
    counts = overlap(train, inputs)
    stats = {"overlap": {"local": counts, "after_hours": overlap(peer, inputs)}}
    stats["mbpp_plus_shared_ids"] = len(
        {i["task_id"].lower() for i in read("mbppplus.jsonl")} & set(manifest["ids"])
    )
    stats["training_checks"] = sum(len(cand[k]["tests"]) for k in manifest["ids"])
    stats["same_function_name"] = len(
        {cand[k]["function"] for k in manifest["ids"]} & {x["entry_point"] for x in he}
    )
    stats["hashes"] = {
        p.name: sha(p)
        for p in (root / "refs").iterdir()
        if p.suffix in (".jsonl", ".parquet", ".gz", ".json")
        and p.name not in {"official.jsonl", "official.gz", "release-bisect.json"}
    }
    stats["models"] = {}
    for a, b in [("stock", "v2b"), ("stock", "kestrel-stock"), ("v2b", "kestrel-v2b")]:
        r = json.loads((root / f"{a}-to-{b}.json").read_text())
        assert (
            r["keys"] == 1244
            and len(r["changed"]) == 120
            and r["experts"] == 176
            and not r["outside"]
        )
        assert [z["n"] for z in r["bands"].values()] == [30, 60, 30]
        if b.startswith("kestrel-"):
            assert not r["rne_errors"] and r["truncation_disagreements"] > 0
            receipt = json.loads((root / f"train-{a}.json").read_text())
            assert (
                receipt["data"] == manifest["train_sha256"] and receipt["rows"] == 256
            )
            assert len(receipt["history"]) == receipt["steps"] == 32
        stats["models"][b] = {
            "parent": a,
            "frobenius": sum(x["sum_sq"] for x in r["bands"].values()) ** 0.5,
            "changed": sum(x["changed"] for x in r["bands"].values()),
            "band_norms": [v["norm"] for v in r["bands"].values()],
            "band_rms": [v["rms"] for v in r["bands"].values()],
        }
    dump("integrity.json", stats)
    print(stats["overlap"], stats["training_checks"], stats["mbpp_plus_shared_ids"])


if __name__ == "__main__":
    main()
