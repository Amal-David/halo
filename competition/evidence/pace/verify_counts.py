"""Recompute reported metrics from recorded verdicts with Python's standard library."""

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

folder = Path(__file__).resolve().parent


def verify():
    prompts = {}
    for line in (folder / "checksums.txt").read_text().splitlines():
        expected, name = line.split("  ", 1)
        assert hashlib.sha256((folder.parents[2] / name).read_bytes()).hexdigest() == expected, name
    for view in ("greedy", "joint", "extended"):
        path = folder / (view + "-summary.json")
        if view == "extended" and not path.exists():
            continue
        data = json.loads(path.read_text())
        seen = set()
        cells = defaultdict(list)
        with (folder / (view + "-tasks.csv")).open() as fh:
            for row in csv.DictReader(fh):
                name = row["arm"]
                ident = row["id"]
                setting = "/".join(row[col] for col in ("family", "cap", "effort", "seed"))
                key = (name, setting, ident)
                assert key not in seen
                seen.add(key)
                assert prompts.setdefault((row["effort"], ident), row["prompt_hash"]) == row["prompt_hash"]
                assert 0 < int(row["tokens"]) <= int(row["cap"])
                cells[name, setting].append(row)
        assert {a for a, _ in cells} == data["profile"].keys()
        for arm, profile in data["profile"].items():
            n = solved = spent = cutoffs = 0
            by_family = defaultdict(list)
            assert {k for a, k in cells if a == arm} == data["cells"][arm].keys()
            for point, counts in data["cells"][arm].items():
                observations = cells[arm, point]
                passes = sum(r["status"] == "pass" for r in observations)
                tokens = sum(int(r["tokens"]) for r in observations)
                assert (
                    len(observations) == counts["tasks"] and passes == counts["solved"] and tokens == counts["tokens"]
                )
                n += len(observations)
                solved += passes
                spent += tokens
                cutoffs += sum(r["status"] == "cutoff" for r in observations)
                by_family[counts["family"]].append(100 * passes / len(observations))
            assert len(by_family) == 5
            score = mean(mean(v) for v in by_family.values())
            assert abs(score - profile["mean"]) < 1e-9
            assert n == profile["tasks"] and n == (4644 if view == "greedy" else 4365)
            assert solved == profile["solved"] and spent == profile["tokens"] and cutoffs == profile["cutoffs"]
            assert abs(spent / solved - profile["tps"]) < 1e-9
            sys.stdout.write(f"{view} {arm} {score:.4f} {solved} {n} {spent}\n")
    assert len(prompts) == 2910

    rules = json.loads((folder / "rule-results.json").read_bytes())
    for arm, settings in rules["items"].items():
        for cap, counts in rules["summary"][arm].items():
            seeds = [settings[f"{cap}-{seed}"] for seed in (37, 43, 71)]
            both = [
                sum(
                    row["status"] == cases[key[:-1] + "1"]["status"] == "pass"
                    for key, row in cases.items()
                    if key.endswith("/0")
                )
                for cases in seeds
            ]
            graded = [row for cases in seeds for row in cases.values()]
            assert len(graded) == 96 and sum(both) == counts["both"] and both == counts["by_seed"]
            assert sum(row["status"] == "pass" for row in graded) == counts["passes"]
            assert sum(row["status"] == "cutoff" for row in graded) == counts["cutoffs"]

    rehearsal = json.loads((folder / "rehearsal.json").read_bytes())
    primary = json.loads((folder / "joint-summary.json").read_bytes())
    for arm, repeat in rehearsal.items():
        runs = json.loads((folder / f"rehearsal-{arm}.json").read_bytes())["per_seed"]
        assert set(runs) == {"seed-37", "seed-43", "seed-71"}
        assert all(len(x["grades"]) == 1455 for x in runs.values())
        assert sum(v == "pass" for x in runs.values() for v in x["grades"].values()) == repeat["solved"]
        assert sum(x["tokens"] for x in runs.values()) == repeat["tokens"]
        assert repeat["profile_original"] == primary["profile"][arm]["mean"]
        rates = [
            100 * runs["seed-" + str(r["seed"])]["passed"][r["family"]] / r["tasks"]
            for r in primary["cells"][arm].values()
        ]
        assert abs(mean(rates) - repeat["profile_repeat"]) < 1e-9
        sys.stdout.write(f"repeat {arm} {mean(rates):.4f}\n")


if __name__ == "__main__":
    verify()
