"""Use the EvalPlus input sets and checker in a network-disabled CPU job."""

import ast
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

if modal.is_local():
    from grade import extract, run
    from panel import dump, read
    from prior_analysis import literal


root = Path(__file__).resolve().parent
app = modal.App("halo-pace-grader")
if modal.is_local():
    from grade import app as grader

    app.include(grader)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .env({"SETUPTOOLS_SCM_PRETEND_VERSION_FOR_EVALPLUS": "0.3.1+g26d6d00"})
    .pip_install(
        "numpy==1.26.4",
        "psutil==6.1.1",
        "https://codeload.github.com/evalplus/evalplus/zip/26d6d00bb1fd0fa37f39c99d5290da67891d1c5e",
        extra_options="--no-deps",
    )
    .env({"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    .add_local_file(root.parent / "refs/plusinputs.jsonl", "/tmp/he.jsonl")
)


@app.function(
    image=image,
    cpu=2,
    memory=8192,
    timeout=1250,
    block_network=True,
    retries=0,
    max_containers=4,
)
def score(solutions):
    from evalplus.eval import untrusted_check  # noqa: PLC0415 — only installed in the worker image
    from evalplus.gen.util import trusted_exec  # noqa: PLC0415 — only installed in the worker image

    results = {}
    for line in Path("/tmp/he.jsonl").read_text().splitlines():
        t = json.loads(line)
        key = t["task_id"]
        if key not in solutions:
            continue
        oracle = t["prompt"] + t["canonical_solution"]
        code = solutions[key] if solutions[key] is not None else oracle
        status = []
        for field in ["base_input", "plus_input"]:
            expected, duration = trusted_exec(
                oracle, t[field], t["entry_point"], record_time=True
            )
            verdict, _ = untrusted_check(
                "humaneval",
                code,
                t[field],
                t["entry_point"],
                expected=expected,
                atol=t["atol"],
                ref_time=duration,
                fast_check=True,
                min_time_limit=1.0,
                gt_time_limit_factor=4.0,
            )
            status.append(verdict)
            del expected
            if verdict != "pass":
                break
        results[key] = (
            "pass" if status == ["pass", "pass"] else field + "-" + status[-1]
        )
    return results


@app.local_entrypoint()
def main(arms: str, confirm: bool = False):


    names = arms.split(",")
    assert len(set(names)) == len(names)
    tests = {t["task_id"]: t for t in read("plusinputs.jsonl")}
    if arms == "oracle":
        result = score.remote(dict.fromkeys(tests))
        dump("evalplus-canonical.json", result)
        print(Counter(result.values()), [k for k, v in result.items() if v != "pass"])
        return
    control = json.loads((root / "evalplus-canonical.json").read_text())
    assert control.keys() == tests.keys()
    assert {k: v for k, v in control.items() if v != "pass"} in (
        {},
        {"HumanEval/32": "plus_input-fail"},
    )
    carry = json.loads((root.parent / "carry_expected.json").read_text())
    crux = {r["id"]: ast.literal_eval(r["output"]) for r in read("crux.jsonl")}
    other = json.loads((root.parent / "holdout-tests.json").read_text())
    new = json.loads((root / "fresh-tests.json").read_text())
    assert not other.keys() & new.keys()
    custom = other | new
    work = defaultdict(set)
    result = {}
    suites = (
        ("", set(tests) | set(carry)),
        ("-sweep", set(tests) | set(carry)),
        ("-fresh", set(new)),
        ("-holdout", set(other)),
        ("-crux", set(crux)),
    )
    if confirm:
        suites = (("-joint", set(custom) | set(tests) | set(carry) | set(crux)),)
    for arm in names:
        for suffix, keys in suites:
            tag = arm + suffix
            rows = json.loads((root / (tag + ".json")).read_text())["rows"]
            result[tag] = {}
            for mode, records in rows.items():
                assert set(records) == keys
                grades = {}
                result[tag][mode] = grades
                for key, r in records.items():
                    text = r["answer"].strip()
                    if r["finish"] != "stop" or not text:
                        grades[key] = "cutoff" if r["finish"] == "length" else "empty"
                    elif key in carry:
                        ref = carry[key]
                        if isinstance(ref, dict):
                            try:
                                value = json.loads(text)
                            except ValueError:
                                value = None
                            valid = value == ref and type(value["count"]) is int
                        else:
                            valid = text == ref
                        grades[key] = "pass" if valid else "wrong"
                    elif key in crux:
                        grades[key] = "pass" if literal(text, crux[key]) else "wrong"
                    else:
                        entry = (
                            tests[key]["entry_point"]
                            if key in tests
                            else custom[key]["entry"]
                        )
                        code, reason = extract(text, entry)
                        if code:
                            work[key, code].add((tag, mode))
                        else:
                            grades[key] = reason

    def record(key, code, verdict):
        for tag, mode in work[key, code]:
            result[tag][mode][key] = verdict

    def grade_humaneval():
        batches = []
        idx = Counter()
        for k, c in work:
            if k not in tests:
                continue
            if idx[k] == len(batches):
                batches.append({})
            batches[idx[k]][k] = c
            idx[k] += 1
        print(
            len(batches), "EvalPlus batches", sum(len(x) for x in batches), flush=True
        )
        for batch, verdicts in zip(batches, score.map(batches), strict=True):
            assert batch.keys() == verdicts.keys()
            for k, v in verdicts.items():
                record(k, batch[k], v)

    cases = [(k, c) for k, c in work if k in custom]
    chunks = [
        [(i, c, custom[k]["tests"]) for i, (k, c) in enumerate(cases) if i % 3 == j]
        for j in range(3)
    ]
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(grade_humaneval)
        for chunk, verdicts in zip(chunks, run.map(chunks), strict=True):
            assert {k for k, _, _ in chunk} == verdicts.keys()
            for i, v in verdicts.items():
                record(*cases[i], v)
        future.result()
    for tag, answers in result.items():
        rows = json.loads((root / (tag + ".json")).read_text())["rows"]
        for mode, verdicts in answers.items():
            assert verdicts.keys() == rows[mode].keys()
            print(tag, mode, len(verdicts), Counter(verdicts.values()), flush=True)
        dump(tag + "-scores.json", answers)
