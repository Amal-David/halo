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
app = modal.App("halo-pace-distill")
vol = modal.Volume.from_name("halo-inkling-coding-dec13", version=2)
image = image.add_local_file(root / "worker.py", "/tmp/infer_worker.py").add_local_file(
    root / "teacher_inputs.json", "/tmp/prompts.json"
)


@app.function(
    image=image,
    gpu="B200",
    cpu=10,
    memory=98304,
    timeout=1320,
    retries=0,
    max_containers=1,
    volumes={"/vault": vol},
)
def decode(arm):

    assert arm == "v2b"
    model = Path("/vault") / arm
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
    subprocess.run(
        ["/usr/bin/python3", "/tmp/infer_worker.py", str(model)], check=True, env=env
    )
    results = Path("/tmp/answers.json").read_text()
    (Path("/vault/pace-01") / "candidates.json").write_text(results)
    vol.commit()
    return json.loads(results)


@app.local_entrypoint()
def main():
    value = decode.remote("v2b")
    (root / "pool-index.json").write_text(json.dumps(value, indent=2))
    print(value["gpu"], value["engine"], len(value["candidates"]))
