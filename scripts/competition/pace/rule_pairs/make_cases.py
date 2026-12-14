"""Original paired implementation tasks. Each test pair differs on one rule."""

import json
import random
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parent
rng = random.Random(631426)
cases = []


def add(name, contract, choices, examples, oracle):
    assert len(choices) == 2
    outputs = []
    for version, choice in enumerate(choices):
        key = f"{name}/{version}"
        prompt = f"Write a Python function named {name}(xs). {contract} {choice} Do not mutate xs. Return the complete implementation in a single Python code block, with any imports and no explanation."
        answers = [oracle(xs, version) for xs in examples]
        outputs.append(answers)
        cases.append(
            {
                "id": key,
                "prompt": prompt,
                "inputs": examples,
                "expected": answers,
                "entry": name,
            }
        )
    assert sum(a != b for a, b in zip(*outputs, strict=True)) >= 6, name


def histories(alphabet):
    return [[], list(alphabet), list(reversed(alphabet))] + [
        rng.choices(alphabet, k=n) for n in range(2, 34)
    ]


ids = ["east", "west", "north", "south"]
numbers = histories([-5, -2, 0, 1, 3, 3, 8, 0])
events = histories([(i, v) for i in ids for v in [-3, 2, 0, 4]])


def trace(xs, version):
    state = 0
    stack = []
    for x in xs:
        if x == "begin":
            stack.append(state)
        elif x == "abort":
            if stack:
                state = stack.pop()
        elif x == "keep":
            if stack:
                stack.pop()
        else:
            state += x
    return state if version or not stack else stack[0]


add(
    "draft_total",
    "Start at zero. xs contains integers to add and strings. 'begin' pushes the current total, 'abort' restores and pops the newest snapshot, 'keep' pops it without changing the total. Ignore unmatched abort and keep. Snapshots may nest.",
    [
        "At the end, abort every open snapshot. Return the integer total.",
        "At the end, keep every open snapshot. Return the integer total.",
    ],
    histories(["begin", "begin", "abort", "keep", 3, -5, 9]),
    trace,
)


def queue(xs, version):
    q = []
    for x in xs:
        if x in q:
            if version:
                q.remove(x)
            else:
                continue
        q.append(x)
        q = q[-3:]
    return q


add(
    "recent_stops",
    "Read station names from xs left to right. Keep a line of at most three distinct names. Append new ones, evicting the first if full. Return the line as a list from front to back.",
    [
        "A name already present stays where it is.",
        "Move a name already present to the back.",
    ],
    histories(ids),
    queue,
)


def balances(xs, v):
    sums = Counter()
    for k, x in xs:
        sums[k] += x
        if v:
            sums[k] = max(0, sums[k])
    return {k: max(0, x) for k, x in sums.items()}


add(
    "stock_levels",
    "xs contains pairs (item, signed change). Every balance starts at zero. Return a dict for all items seen including zeros.",
    [
        "Sum all changes per item and clamp each final negative balance to zero only at the end.",
        "Clamp a negative balance back to zero immediately after each change.",
    ],
    events,
    balances,
)


def weighted(xs, v):
    out = {}
    for k, x in xs:
        if k not in out or (abs(x) >= abs(out[k]) if v else abs(x) > abs(out[k])):
            out[k] = x
    return out


add(
    "loudest",
    "xs contains pairs (channel, signed integer). Return a dict giving the original signed reading with the largest absolute value for each channel seen.",
    [
        "Break ties in favor of the earliest reading.",
        "Break ties in favor of the latest reading.",
    ],
    histories([(i, x) for i in ids[:2] for x in [-9, 9, 2, -2]]),
    weighted,
)


def bands(xs, v):
    out = []
    for n in xs:
        if out and abs(n - out[-1][-1 if v else 0]) <= 3:
            out[-1].append(n)
        else:
            out.append([n])
    return out


add(
    "runs_by_gap",
    "Group the integers xs consecutively in input order. Start with a group for the first number, or return [] if empty. Return a list of lists.",
    [
        "Append to the latest group when within 3 inclusive of its first value, otherwise start a new group.",
        "Append to the latest group when within 3 inclusive of its last value, otherwise start a new group.",
    ],
    numbers,
    bands,
)


def counter(xs, v):
    out = []
    for x in xs:
        if x == 0:
            out = []
        elif x < 0:
            if out:
                out.pop(0 if v else -1)
        else:
            out.append(x)
    return out


add(
    "pending_tickets",
    "xs contains integers. Positive values are appended to the waiting list, including duplicates. Zero clears it. Each negative number removes one ticket if present. Return the remaining values in insertion order.",
    ["Each removal takes the newest ticket.", "Each removal takes the oldest ticket."],
    histories([3, 5, 7, 8, 9, -1, -2, 0]),
    counter,
)


def dedup(xs, v):
    winners = {}
    for i, (k, x) in enumerate(xs):
        if x:
            winners[k] = (i, x)
        elif v:
            winners.pop(k, None)
    return [k for k, _ in sorted(winners.items(), key=lambda a: a[1][0])]


add(
    "active_shelves",
    "Read xs as (shelf, quantity) pairs. A nonzero quantity activates the shelf and updates its order. Return a list of the active shelf names ordered by their last nonzero record, earliest first.",
    [
        "Ignore zero records entirely.",
        "A zero record deactivates the shelf until its next nonzero record.",
    ],
    events,
    dedup,
)


def windows(xs, v):
    return [sum(xs[max(0, i - 2) : i + 1]) for i in range(2 if v else 0, len(xs))]


add(
    "moving_load",
    "Compute trailing sums for a three-position window ending at each successive integer in xs. Return a list in input order.",
    [
        "Include partial windows at the start.",
        "Only include windows with all three positions.",
    ],
    numbers,
    windows,
)


def runs(xs, v):
    out = []
    for x in sorted(set(xs)):
        if out and x <= out[-1][1] + 1 + v:
            out[-1] = (out[-1][0], x)
        else:
            out.append((x, x))
    return out


add(
    "bin_spans",
    "xs contains unordered integer positions, possibly repeated. Return a sorted list of inclusive (start, end) tuples for runs of unique positions. Always join adjacent positions.",
    [
        "A gap of one missing position splits two runs.",
        "Bridge gaps of one missing position, splitting only if at least two positions are missing.",
    ],
    numbers,
    runs,
)


def keys(xs, v):
    vals = {}
    for k, x in xs:
        if k not in vals or v:
            vals[k] = x
    return sorted(vals, key=lambda k: (-vals[k], k))


add(
    "podium",
    "xs contains pairs (name, integer score). Return a list of distinct names ordered by descending selected score, breaking ties alphabetically ascending.",
    ["Select the first score for each name.", "Select the last score for each name."],
    events,
    keys,
)


def cycle(xs, v):
    k = 0
    out = []
    for x in xs:
        if x == 0:
            if v:
                k = 0
        else:
            out.append((x, k))
            k = (k + 1) % 3
    return out


add(
    "parcel_round",
    "Assign nonzero integer parcel codes from xs to bins 0,1,2 cyclically starting at 0. Output a list of (code, bin) tuples in arrival order. Never output a zero parcel.",
    ["A zero resets the next bin to 0.", "A zero leaves the next bin unchanged."],
    numbers,
    lambda xs, v: cycle(xs, 1 - v),
)


def undo(xs, v):
    done = []
    redo = []
    for item in xs:
        if item == "undo":
            if done:
                redo.append(done.pop())
        elif item == "redo":
            if redo:
                done.append(redo.pop())
        else:
            done.append(item)
            if not v:
                redo.clear()
    return done


add(
    "scratchpad",
    "An initially empty list receives each integer from xs by appending it. The string 'undo' moves the last value to a stack. The string 'redo' restores the top of that stack to the list. Empty operations do nothing. Return the list.",
    [
        "Appending a new integer clears the redo stack.",
        "Appending a new integer preserves the redo stack.",
    ],
    histories([1, 2, 3, "undo", "undo", "redo", "redo"]),
    undo,
)


def quota(xs, v):
    output = []
    total = 0
    for x in xs:
        if total + x > 10:
            if v:
                continue
            break
        output.append(x)
        total += x
    return output


add(
    "fit_cart",
    "xs contains nonnegative prices. Scan from the start, accepting items while their cumulative cost stays at or below ten. Return the accepted prices in order.",
    [
        "Stop at the first item that would exceed ten.",
        "Skip an item that would exceed ten and keep considering later items.",
    ],
    histories([4, 6, 8, 2, 1, 7, 0]),
    quota,
)


def tally(xs, v):
    out = Counter()
    for i, k in enumerate(xs):
        if v or i == 0 or k != xs[i - 1]:
            out[k] += 1
    return dict(out)


add(
    "beacons",
    "xs is a sequence of strings naming beacons. Return a dict mapping each observed name to its count.",
    [
        "Count a contiguous run of the same name only once.",
        "Count every observation, even consecutive repetitions.",
    ],
    histories(ids[:3]),
    tally,
)


def join_rows(xs, v):
    out = {}
    for k, x in xs:
        if x == 0:
            out[k] = 0
        elif v:
            out[k] = x
        else:
            out[k] = out.get(k, 0) + x
    return out


add(
    "meters",
    "xs contains (meter, reading) pairs with integer readings. A zero resets that meter to zero. Return a dict containing every seen meter, with each meter initially zero.",
    [
        "Every nonzero reading adds to that meter.",
        "Every nonzero reading replaces that meter's value.",
    ],
    events,
    join_rows,
)


def segments(xs, v):
    cells = [[]]
    for x in xs:
        if x == 0:
            cells.append([])
        else:
            cells[-1].append(x)
    return [sum(c) for c in cells if v or c]


add(
    "subtotals",
    "Split the integer list xs at every zero, excluding the zeros. Return a list with the sum of each selected segment in order. An empty input has one empty segment.",
    [
        "Exclude empty segments. Keep nonempty ones even when their sum is zero.",
        "Include every empty segment as a zero, even at either end.",
    ],
    numbers,
    segments,
)

if __name__ == "__main__":
    rng.shuffle(cases)
    prompts = [
        {"id": q["id"], "messages": [{"role": "user", "content": q["prompt"]}]}
        for q in cases
    ]
    checks = {}
    for r in cases:
        body = []
        for inp, out in zip(r["inputs"], r["expected"], strict=True):
            body.extend(
                [
                    f"_argument={inp!r}",
                    f"_answer={r['entry']}(_argument)",
                    f"assert _argument=={inp!r}",
                    f"assert type(_answer) is type({out!r}) and _answer=={out!r}",
                ]
            )
        checks[r["id"]] = {"entry": r["entry"], "tests": "\n".join(body)}
    for name, items in (("joint.json", prompts), ("checks.json", checks)):
        (root / name).write_text(json.dumps(items, ensure_ascii=False, indent=2))
    print(len(prompts), sum(len(q["inputs"]) for q in cases))
