"""Grade pure Python tasks on a separate CPU container with network disabled and no mounts."""

import ast
import concurrent.futures
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import modal

if modal.is_local():
    from panel import dump


app = modal.App("halo-inkling-judge")
root = Path(__file__).resolve().parent
image = modal.Image.from_registry(
    "public.ecr.aws/whitecircle/halo:hopper-1.3.1"
).entrypoint([])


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


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=720,
    retries=0,
    block_network=True,
    max_containers=3,
)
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


@app.local_entrypoint()
def main():

    cases = json.loads((root / "train_tests.json").read_text())
    result = run.remote(cases)
    assert set(result) == {k for k, _, _ in cases}
    dump("oracle.json", result)
    print(
        "MBPP training programs passing all supplied tests",
        sum(v == "pass" for v in result.values()),
        "of",
        len(cases),
    )
