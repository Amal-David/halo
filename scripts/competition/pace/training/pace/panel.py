"""Freeze the generation inputs independently of test execution and model selection."""

import json
import re
from pathlib import Path

root = Path(__file__).resolve().parent
refs = root.parent / "refs"


def read(file):
    return [
        json.loads(line)
        for line in (refs / file).read_text().splitlines()
        if line.strip()
    ]


def dump(name, records):
    (root / name).write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")


def normalize(s):
    return " ".join(re.findall(r"\w+", s.casefold()))


def shingles(s):
    words = normalize(s).split()
    return {" ".join(words[i : i + 13]) for i in range(len(words) - 12)}
