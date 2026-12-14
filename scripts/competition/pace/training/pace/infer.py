"""Pinned, public vLLM distribution for Mini inference only."""

import json
import os
import subprocess
from pathlib import Path

import modal

root = Path(__file__).resolve().parent

image = (
    modal.Image.from_registry(
        "vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e",
        add_python="3.12",
    )
    .entrypoint([])
    .env(
        {
            "VLLM_NO_USAGE_STATS": "1",
            "DO_NOT_TRACK": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
        }
    )
)
app = modal.App("halo-pace-benchmark")
vol = modal.Volume.from_name("halo-inkling-coding-dec13", version=2)
image = image.add_local_file(
    root / "infer_worker.py", "/tmp/infer_worker.py"
).add_local_file(root.parent / "prompts.json", "/tmp/prompts.json")
for data in ("crux-prompts", "holdout-prompts", "fresh", "joint"):
    image = image.add_local_file(
        (root if data in {"fresh", "joint"} else root.parent) / f"{data}.json",
        f"/tmp/{data}.json",
    )


@app.function(
    image=image,
    gpu="B200",
    cpu=10,
    memory=98304,
    timeout=1450,
    retries=0,
    max_containers=3,
    volumes={"/vault": vol},
)
def decode(arm, confirm):

    assert arm in {"stock", "v2b", "pace-01", "kestrel-v2b"}
    model = Path("/vault") / arm
    if arm in {"kestrel-v2b", "pace-01"}:
        assert (model / "record.json").exists()
        model = model / "model"
    assert (model / "model.safetensors.index.json").exists()
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        PYTHONDONTWRITEBYTECODE="1",
        VLLM_NO_USAGE_STATS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    env.pop("PYTHONPATH", None)
    args = ["/usr/bin/python3", "/tmp/infer_worker.py", str(model)]
    if confirm:
        args.append("--confirm")
    subprocess.run(args, check=True, env=env, timeout=990 if confirm else 1400)
    results = {}
    for suite in (
        ("joint",) if confirm else ("base", "sweep", "fresh", "holdout", "crux")
    ):
        raw = Path(f"/tmp/{suite}-answers.json").read_bytes()
        (Path("/vault/pace-01") / f"{arm}-{suite}.json").write_bytes(raw)
        results[suite] = json.loads(raw)
    vol.commit()
    return results


@app.local_entrypoint()
def main(arms: str, confirm: bool = False):
    names = arms.split(",")
    out = []
    for arm, value in zip(
        names,
        decode.map(names, [confirm] * len(names), return_exceptions=True),
        strict=True,
    ):
        if isinstance(value, Exception):
            print(arm, str(value)[:240], flush=True)
            continue
        for suite, record in value.items():
            filename = arm + ("" if suite == "base" else "-" + suite) + ".json"
            (root / filename).write_text(json.dumps(record, indent=2))
            print(arm, suite, record["gpu"], record["elapsed_s"], flush=True)
        out.append(arm)
    assert out == names
