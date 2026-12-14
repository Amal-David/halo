"""Execute only in an isolated, network-disabled grading container without model or credential mounts."""

import ast
import concurrent.futures
import gzip
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parent


def extract(text, entry):
    blocks = re.findall(
        r"```(?:python3?|py)?[ \t]*\n([\s\S]*?)```", text, re.IGNORECASE
    )
    code = (blocks[0] if blocks else text).strip()
    if not code:
        return None, "empty"
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None, "syntax"
    if not any(isinstance(x, ast.FunctionDef) and x.name == entry for x in tree.body):
        return None, "entry"
    allowed = {
        "typing",
        "types",
        "collections",
        "math",
        "itertools",
        "heapq",
        "decimal",
        "operator",
        "statistics",
        "bisect",
        "functools",
        "copy",
        "array",
        "re",
        "cmath",
        "datetime",
        "string",
        "fractions",
        "hashlib",
        "random",
        "numpy",
        "__future__",
        "calendar",
        "unicodedata",
        "sys",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(
            alias.name.split(".")[0] not in allowed for alias in node.names
        ):
            return None, "unsupported"
        if (
            isinstance(node, ast.ImportFrom)
            and (node.module or "").split(".")[0] not in allowed
        ):
            return None, "unsupported"
        if isinstance(node, ast.Name) and node.id in {
            "open",
            "exec",
            "compile",
            "__import__",
            "breakpoint",
            "exit",
            "quit",
            "input",
        }:
            return None, "unsupported"
    return code, "ok"


def run(cases):

    def case(record):
        key, solution, test = record
        with tempfile.TemporaryDirectory() as scratch:
            script = Path(scratch) / "case.py"
            script.write_text(
                "import resource\nresource.setrlimit(resource.RLIMIT_CPU,(4,5))\nresource.setrlimit(resource.RLIMIT_AS,(1700000000,1700000000))\nresource.setrlimit(resource.RLIMIT_FSIZE,(1000000,1000000))\n"
                + solution
                + "\n"
                + test
                + '\nprint("check-complete")\n'
            )
            try:
                out = subprocess.run(
                    [sys.executable, "-I", "-B", str(script)],
                    cwd=scratch,
                    env={
                        "PATH": "/usr/bin:/bin",
                        "OPENBLAS_NUM_THREADS": "1",
                        "OMP_NUM_THREADS": "1",
                        "MKL_NUM_THREADS": "1",
                        "PYTHONHASHSEED": "0",
                    },
                    capture_output=True,
                    timeout=9,
                    check=False,
                )
                if out.returncode == 0 and out.stdout.endswith(b"check-complete\n"):
                    return key, "pass"
                last = out.stderr.decode(errors="replace").splitlines()[-1:] or [
                    "failed"
                ]
                return key, last[0].split(":")[0][:40] if re.match(
                    "^[A-Za-z]+Error", last[0]
                ) else "failed"
            except subprocess.TimeoutExpired:
                return key, "timeout"

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(case, cases))


def literal(answer, expected):
    try:
        value = ast.literal_eval(answer.strip())
    except (ValueError, TypeError, SyntaxError, OverflowError, RecursionError):
        return False
    return type(value) is type(expected) and value == expected


def score(solutions):
    from evalplus.eval import untrusted_check  # noqa: PLC0415 — optional EvalPlus checker
    from evalplus.gen.util import trusted_exec  # noqa: PLC0415 — optional EvalPlus checker

    results = {}
    for line in references():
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


def references():
    raw = gzip.decompress((root / "plusinputs.gz").read_bytes())
    assert (
        hashlib.sha256(raw).hexdigest()
        == "42526ec0e7d5f3ee0b06d6ced98f8c8bae3d76519151bfb3d36f79010645bd7f"
    )
    return raw.decode().splitlines()
