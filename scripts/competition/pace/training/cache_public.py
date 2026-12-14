"""Stage only pinned public models in a dedicated Modal volume."""

import json
from pathlib import Path

import modal

app = modal.App("halo-inkling-coding-cache")
vol = modal.Volume.from_name(
    "halo-inkling-coding-dec13", create_if_missing=True, version=2
)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1")
    .entrypoint([])
    .env({"HF_HOME": "/vault/hf", "HF_HUB_DISABLE_TELEMETRY": "1"})
)
models = {
    "stock": (
        "thinkingmachines/Inkling-2-Mini",
        "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
    ),
    "v2b": (
        "ayushchinmay/inkling2-v2b-merged",
        "60602732b5d15853abe7fcfda589a5fcb03a3183",
    ),
}


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    timeout=1000,
    retries=0,
    volumes={"/vault": vol},
    max_containers=1,
)
def fetch():

    from huggingface_hub import snapshot_download  # noqa: PLC0415 — only installed in the worker image
    from safetensors import safe_open  # noqa: PLC0415 — only installed in the worker image

    stats = {}
    for tag, (model, revision) in models.items():
        folder = Path("/vault") / tag
        print("Downloading", tag, revision, flush=True)
        snapshot_download(
            model,
            revision=revision,
            local_dir=folder,
            allow_patterns=["*.json", "*.jinja", "model-*.safetensors", "tiktoken/*"],
            max_workers=4,
        )
        idx = json.loads((folder / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        names = set()
        for path in set(idx.values()):
            with safe_open(folder / path, framework="pt", device="cpu") as f:
                assert all(idx[k] == path for k in list(f.keys()))
                names.update(f.keys())
        assert names == set(idx)
        stats[tag] = [
            model,
            revision,
            len(names),
            sum((folder / p).stat().st_size for p in set(idx.values())),
        ]
        (folder / "source.json").write_text(json.dumps(stats[tag]))
        print(tag, stats[tag], flush=True)
        vol.commit()
    return stats


@app.local_entrypoint()
def main():

    Path("cache.json").write_text(json.dumps(fetch.remote(), indent=2))
