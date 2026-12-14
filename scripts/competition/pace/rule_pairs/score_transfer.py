"""Execute each unique answer in a separate, network-disabled CPU sandbox, then score all paired seeds."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import modal
from grade import app as sandbox
from grade import extract, run

root = Path(__file__).resolve().parent
app = modal.App("halo-pace-transfer-judge")
app.include(sandbox)


@app.local_entrypoint()
def main():
    metadata = json.loads((root / "checks.json").read_text())
    sha = hashlib.sha256((root / "joint.json").read_bytes()).hexdigest()
    outcomes = {}
    work = defaultdict(list)
    hashes = {}
    devices = set()
    for arm in ["stock", "v2b", "pace-01"]:
        data = json.loads((root / (arm + ".json")).read_text())
        assert data["inputs"] == sha
        devices.add((data["gpu"], data["vllm"]))
        assert data["rows"].keys() == {
            f"{cap}-{seed}" for cap in (512, 1536) for seed in (37, 43, 71)
        }
        outcomes[arm] = {}
        for setting, records in data["rows"].items():
            assert records.keys() == metadata.keys()
            out = {}
            outcomes[arm][setting] = out
            for task, row in records.items():
                assert hashes.setdefault(task, row["input_hash"]) == row["input_hash"]
                assert row["finish"] in ["length", "stop"]
                assert 0 < row["tokens"] <= int(setting.split("-")[0])
                text = row["answer"].strip()
                if row["finish"] == "length" or not text:
                    grade = "cutoff" if row["finish"] == "length" else "empty"
                else:
                    solution, grade = extract(text, metadata[task]["entry"])
                    if solution:
                        work[task, solution].append((arm, setting))
                out[task] = {
                    "status": grade,
                    "tokens": row["tokens"],
                    "prompt_hash": row["input_hash"],
                }
    assert len(devices) == 1 and next(iter(devices))[0] == "NVIDIA B200"
    cases = [(i, code, metadata[key]["tests"]) for i, (key, code) in enumerate(work)]
    solutions = list(work)
    for results in run.map([cases[j::3] for j in range(3)]):
        for idx, verdict in results.items():
            key, code = solutions[idx]
            for arm, mode in work[key, code]:
                outcomes[arm][mode][key]["status"] = verdict
    summary = {}
    for arm, runs in outcomes.items():
        summary[arm] = {}
        for cap in ("512", "1536"):
            selected = [v for k, v in runs.items() if k.startswith(cap + "-")]
            obs = [r for items in selected for r in items.values()]
            assert len(obs) == 96 and all(r["status"] != "ok" for r in obs)
            pairs = [
                sum(
                    rec[k]["status"] == rec[k[:-1] + "1"]["status"] == "pass"
                    for k in rec
                    if k.endswith("/0")
                )
                for rec in selected
            ]
            good = sum(r["status"] == "pass" for r in obs)
            summary[arm][cap] = {
                "passes": good,
                "total": len(obs),
                "both": sum(pairs),
                "total_pairs": len(obs) // 2,
                "by_seed": pairs,
                "cutoffs": sum(r["status"] == "cutoff" for r in obs),
                "mean_tokens": mean(o["tokens"] for o in obs),
                "tokens_per_pass": sum(o["tokens"] for o in obs) / good
                if good
                else None,
            }
    evidence = {
        "summary": summary,
        "executed_programs": len(work),
        "inputs": sha,
        "devices": list(devices),
        "items": outcomes,
    }
    (root / "results.json").write_text(json.dumps(evidence, indent=2))
    print(summary)
