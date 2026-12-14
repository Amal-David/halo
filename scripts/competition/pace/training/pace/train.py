"""One private SFT. Writes to the isolated model volume only."""

import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import modal

root = Path(__file__).resolve().parent
app = modal.App("halo-pace-fit")
vol = modal.Volume.from_name("halo-inkling-coding-dec13", version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1")
    .entrypoint([])
    .env({"HF_HOME": "/vault/hf", "HF_HUB_DISABLE_TELEMETRY": "1"})
    .add_local_file(root / "check_targets.py", "/tmp/check_targets.py")
    .add_local_file(root / "prepare.py", "/tmp/prepare.py")
    .add_local_file(root / "selection.json", "/tmp/selection.json")
    .add_local_file(root / "holdout-hashes.json", "/tmp/holdout-hashes.json")
)


@app.function(
    image=image,
    gpu="H200",
    cpu=8,
    memory=98304,
    timeout=1700,
    retries=0,
    max_containers=1,
    volumes={"/vault": vol},
)
def fit():

    import torch  # noqa: PLC0415 — only installed in the worker image
    import yaml  # noqa: PLC0415 — only installed in the worker image
    from safetensors import safe_open  # noqa: PLC0415 — only installed in the worker image

    parent = "v2b"
    tag = "pace-01"
    start = time.monotonic()
    model = Path("/vault") / parent
    dest = Path("/vault") / tag
    prior = json.loads((model / "source.json").read_text())
    signature = hashlib.sha256(Path("/tmp/selection.json").read_bytes()).hexdigest()
    if (dest / "record.json").exists():
        rec = json.loads((dest / "record.json").read_text())
        assert rec["selection"] == signature and rec["parent"] == prior
        return rec
    repo = Path("/tmp/halo")
    base = "f46dfdbb0bd1217101ed308fd449485d0602d01e"
    subprocess.run(
        [
            "git",
            "clone",
            "-q",
            "-b",
            "competition",
            "--depth",
            "1",
            "https://github.com/whitecircle/halo.git",
            repo,
        ],
        check=True,
    )
    subprocess.run(["git", "fetch", "--depth=1", "origin", base], cwd=repo, check=True)
    subprocess.run(["git", "checkout", "--detach", "-q", base], cwd=repo, check=True)
    assert (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip()
        == base
    )
    dest.mkdir(exist_ok=True)
    subprocess.run(
        ["python", "/tmp/check_targets.py", str(model), str(dest)],
        cwd=repo,
        env=dict(
            os.environ,
            PYTHONPATH=str(repo),
            HF_HUB_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
        ),
        check=True,
    )
    coverage = json.loads((dest / "coverage.json").read_text())
    digest = hashlib.sha256(Path("/tmp/train.jsonl").read_bytes()).hexdigest()
    vol.commit()
    recipe = yaml.safe_load(
        (repo / "examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml").read_text()
    )
    recipe.update(
        model_name_or_path=str(model),
        dataset=["/tmp/train.jsonl"],
        test_size=None,
        dataset_num_proc=2,
        train_on_completions_only=True,
        packing=False,
        max_length=1536,
        reasoning_effort_field="effort",
        gradient_accumulation_steps=8,
        gradient_checkpointing=True,
        learning_rate=0.00004,
        warmup_steps=4,
        num_train_epochs=1,
        max_steps=40,
        save_strategy="steps",
        save_steps=40,
        save_only_model=True,
        save_total_limit=1,
        output_dir=str(dest / "adapter"),
        eval_strategy="no",
        logging_steps=1,
        seed=42,
        data_seed=42,
        report_to="none",
        push_to_hub=False,
    )
    if coverage[-1]["eos_override"]:
        recipe["eos_token"] = coverage[-1]["eos_override"]
    config = dest / "sft.yaml"
    config.write_text(yaml.safe_dump(recipe))
    env = dict(
        os.environ,
        PYTHONPATH=str(repo),
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        WANDB_MODE="disabled",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
    )

    def execute(args, stage):
        with (dest / (stage + ".log")).open("w") as file:
            cp = subprocess.Popen(
                ["python", *args],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                cwd=repo,
                env=env,
            )
            for line in cp.stdout:
                file.write(line)
                if (
                    "loss" in line
                    and "grad_norm" in line
                    or "trainable params" in line.lower()
                ):
                    print(parent, line.strip()[:176], flush=True)
            if cp.wait():
                file.flush()
                print((dest / (stage + ".log")).read_text()[-2400:], flush=True)
                vol.commit()
                raise RuntimeError(f"{parent} {stage} failed")

    checkpoint = dest / "adapter/checkpoint-40"
    print(parent, "training", coverage[-1], flush=True)
    if not (checkpoint / "trainer_state.json").is_file():
        execute(["scripts/training/sft.py", str(config)], "training")
    train_s = time.monotonic() - start
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    assert state["global_step"] == 40
    with safe_open(
        checkpoint / "adapter_model.safetensors", framework="pt", device="cpu"
    ) as f:
        keys = f.keys()
        assert len(keys) == 240 and all(
            "self_attn." in k and "lora_" in k for k in keys
        )
        params = sum(f.get_tensor(k).numel() for k in keys)
    assert params == 7716864
    vol.commit()
    out = dest / "model"
    print(parent, "merging", params, flush=True)
    execute(
        [
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            str(checkpoint),
            "--output_dir",
            str(out),
            "--streaming",
        ],
        "merge",
    )
    assets = []
    for asset in model.iterdir():
        if asset.name in {
            "tokenizer_config.json",
            "tokenizer.json",
            "special_tokens_map.json",
            "generation_config.json",
            "chat_template.jinja",
        }:
            shutil.copyfile(asset, out / asset.name)
            assets.append(asset.name)
    rec = {
        "serving_assets_from_parent": sorted(assets),
        "parent": prior,
        "data": digest,
        "halo": base,
        "recipe": recipe,
        "hardware": torch.cuda.get_device_name(),
        "rows": 320,
        "selection": signature,
        "coverage": coverage,
        "tokens": coverage[-1]["tokens"],
        "parameters": params,
        "steps": state["global_step"],
        "history": [
            {
                k: x[k]
                for k in ["loss", "grad_norm", "step", "learning_rate", "epoch"]
                if k in x
            }
            for x in state["log_history"]
            if "loss" in x
        ],
        "train_wall_s": train_s,
        "total_s": time.monotonic() - start,
    }
    (dest / "record.json").write_text(json.dumps(rec, indent=2))
    vol.commit()
    return rec


@app.local_entrypoint()
def main():
    r = fit.remote()
    (root / "pace-train.json").write_text(json.dumps(r, indent=2))
    print(r["steps"], r["parameters"], r["total_s"])
