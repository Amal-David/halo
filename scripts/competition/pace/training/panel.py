"""Freeze the generation inputs independently of test execution and model selection."""

import hashlib
import json
import random
import re
from pathlib import Path

root = Path(__file__).resolve().parent
refs = root / "refs"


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


def turns():
    rng = random.Random(703118)
    for i in range(48):
        label = f"K{rng.randint(10000, 99999)}"
        seq = [rng.randrange(1, 40) for _ in range(7)]
        mode = i % 4
        if mode == 0:
            start = f"Write the following readings in ascending order as a comma-separated list. Use no spaces and no other text. Readings {seq}."
            reply = ",".join(map(str, sorted(seq)))
            follow = f"Instead take the three largest readings, keeping duplicates, in descending order. Keep the same format, but put {label}= before the list."
            answer = label + "=" + ",".join(map(str, sorted(seq, reverse=True)[:3]))
        elif mode == 1:
            start = f"Return only valid JSON with the field batch set to {label} and the field status set to pending."
            reply = json.dumps({"batch": label, "status": "pending"})
            follow = f"Keep batch. Replace status with ready and add an integer field count equal to {seq[0]} plus {seq[1]}. No Markdown or extra fields."
            answer = {"batch": label, "status": "ready", "count": seq[0] + seq[1]}
        elif mode == 2:
            start = f"Show only the first, third and last numbers from this series, separated by vertical bars with no spaces. {seq}"
            reply = "|".join(str(seq[k]) for k in (0, 2, 6))
            follow = "Keep that format. Use the original series and replace the third number you displayed with the original series' second number. Double the first displayed number."
            answer = f"{2 * seq[0]}|{seq[2]}|{seq[1]}"
        else:
            start = f"Write only this product label in lowercase: {label}-OAK-{seq[0]}."
            reply = f"{label.lower()}-oak-{seq[0]}"
            follow = f"Change oak to ash and the final number to {seq[1]}. Keep lowercase. Repeat the entire updated label twice, separated by a single slash. Return only the result."
            answer = "/".join([f"{label.lower()}-ash-{seq[1]}"] * 2)
        yield (
            {
                "id": f"carry/{i}",
                "messages": [
                    {"role": "user", "content": start},
                    {"role": "assistant", "content": reply},
                    {"role": "user", "content": follow},
                ],
            },
            answer,
        )


def main():
    tasks = read("plus.jsonl")
    assert len(tasks) == 164 and len({t["task_id"] for t in tasks}) == 164
    prompts = []
    for t in tasks:
        prompts.append(
            {
                "id": t["task_id"],
                "messages": [
                    {
                        "role": "user",
                        "content": "Implement the Python function below. Return the complete function with any imports it needs in a single Python code block. Omit examples, tests and commentary.\n\n"
                        + t["prompt"],
                    }
                ],
            }
        )
    answers = {}
    for request, answer in turns():
        prompts.append(request)
        answers[request["id"]] = answer
    dump("prompts.json", prompts)
    dump("carry_expected.json", answers)
    data = read("a1.jsonl") + read("v2.jsonl")
    assert len(data) == 576
    eval_text = {t["task_id"]: t["prompt"] for t in tasks}
    eval_text.update(
        {p["id"]: " ".join(m["content"] for m in p["messages"]) for p in prompts[164:]}
    )
    needles = {s: k for k, v in eval_text.items() for s in shingles(v)}
    shared = set()
    exact = set()
    messages = 0
    norm = {normalize(v): k for k, v in eval_text.items()}
    for row in data:
        for msg in row["messages"]:
            messages += 1
            for field in ("content", "tool_calls", "reasoning_content"):
                value = msg.get(field)
                if not value:
                    continue
                text = (
                    value
                    if isinstance(value, str)
                    else json.dumps(value, ensure_ascii=False, sort_keys=True)
                )
                if normalize(text) in norm:
                    exact.add(norm[normalize(text)])
                shared.update(needles[g] for g in shingles(text) if g in needles)
    paths = [*refs.glob("*.jsonl"), root / "prompts.json", root / "carry_expected.json"]
    audit = {
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        "train_rows": len(data),
        "train_messages": messages,
        "unique_user_requests": len(
            {
                normalize(m["content"])
                for row in data
                for m in row["messages"]
                if m["role"] == "user"
            }
        ),
        "exact": sorted(exact),
        "shared_13_word": sorted(shared),
    }
    dump("overlap.json", audit)
    print(audit)


if __name__ == "__main__":
    main()
