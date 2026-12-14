"""Compare matching checkpoint tensors in their stored representation on Modal."""

import contextlib
import json
import re
from pathlib import Path

import modal

vol = modal.Volume.from_name(
    "halo-inkling-coding-dec13", create_if_missing=True, version=2
)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1")
    .entrypoint([])
    .env({"HF_HOME": "/vault/hf", "HF_HUB_DISABLE_TELEMETRY": "1"})
)


app = modal.App("halo-mini-band-check")


@app.function(
    image=image, cpu=8, memory=65536, timeout=580, retries=0, volumes={"/vault": vol}
)
def compare(parent, child):

    import torch  # noqa: PLC0415 — only installed in the worker image
    from safetensors import safe_open  # noqa: PLC0415 — only installed in the worker image

    torch.set_num_threads(6)
    paths = [Path("/vault") / x for x in (parent, child)]
    factors = {}
    if child == "pace-01":
        ckpt = paths[1] / "adapter/checkpoint-40"
        cfg = json.loads((ckpt / "adapter_config.json").read_text())
        assert cfg["r"] == 16 and cfg["lora_alpha"] == 32
        with safe_open(
            ckpt / "adapter_model.safetensors", framework="pt", device="cpu"
        ) as f:
            for k in list(f.keys()):
                m = re.search(
                    r"layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj|relative_position_bias)\.linear\.lora_([AB])\.weight$",
                    k,
                )
                if not m:
                    raise ValueError(k)
                factors[int(m[1]), m[2], m[3]] = f.get_tensor(k).float()
        assert len(factors) == 240
        paths[1] = paths[1] / "model"
    indexes = [
        json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
        for folder in paths
    ]
    assert indexes[0].keys() == indexes[1].keys()
    report = {
        "parent": parent,
        "child": child,
        "keys": len(indexes[0]),
        "changed": {},
        "outside": [],
        "rne_errors": {},
        "truncation_disagreements": 0,
        "experts": 0,
        "bands": {},
    }
    with contextlib.ExitStack() as stack:
        readers = [
            {
                f: stack.enter_context(safe_open(p / f, framework="pt", device="cpu"))
                for f in set(i.values())
            }
            for p, i in zip(paths, indexes, strict=True)
        ]
        for key in indexes[0]:
            a, b = [
                rs[ix[key]].get_tensor(key)
                for rs, ix in zip(readers, indexes, strict=True)
            ]
            assert a.dtype == b.dtype and a.shape == b.shape, key
            if ".mlp.experts." in key:
                report["experts"] += 1
            match = re.fullmatch(
                r"model\.llm\.layers\.(\d+)\.attn\.(wq_du|wk_dv|wv_dv|wr_du|wo_ud)\.weight",
                key,
            )
            if not match:
                if not torch.equal(
                    a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)
                ):
                    report["outside"].append(key)
                continue
            n = int(match[1])
            band = "0-5" if n < 6 else ("6-17" if n < 18 else "18-23")
            z = report["bands"].setdefault(
                band,
                {"n": 0, "changed": 0, "sum_sq": 0.0, "elements": 0, "base_sq": 0.0},
            )
            if factors:
                proj = {
                    "wq_du": "q_proj",
                    "wv_dv": "v_proj",
                    "wk_dv": "k_proj",
                    "wr_du": "relative_position_bias",
                    "wo_ud": "o_proj",
                }[match[2]]
                delta = (factors[n, proj, "B"] @ factors[n, proj, "A"]) * 2
                raw = a.float() + delta
                expected = raw.to(torch.bfloat16)
                errors = (
                    (expected.view(torch.int16) != b.view(torch.int16)).sum().item()
                )
                if errors:
                    report["rne_errors"][key] = errors
                truncated = (raw.view(torch.int32) >> 16).to(torch.int16)
                report["truncation_disagreements"] += int(
                    (truncated != b.view(torch.int16)).sum()
                )
            change = b.float() - a.float()
            count = int(change.count_nonzero())
            norm2 = change.square().sum(dtype=torch.float64).item()
            if count:
                report["changed"][key] = [count, a.numel(), norm2]
            z["sum_sq"] += norm2
            z["base_sq"] += a.float().square().sum(dtype=torch.float64).item()
            z["changed"] += count
            z["elements"] += a.numel()
            z["n"] += 1
        for z in report["bands"].values():
            z["norm"] = z["sum_sq"] ** 0.5
            z["rms"] = (z["sum_sq"] / z["elements"]) ** 0.5
            z["relative"] = (z["sum_sq"] / z["base_sq"]) ** 0.5
    return report


@app.local_entrypoint()
def main(parent: str = "v2b", child: str = "pace-01"):
    r = compare.remote(parent, child)
    Path(f"{parent}-to-{child}.json").write_text(json.dumps(r, indent=2))
    print(len(r["changed"]), r["experts"], r["outside"][:6], r["bands"])
    assert len(r["changed"]) == 120 and not r["outside"]
    if child == "pace-01":
        print(
            "RNE mismatches",
            sum(r["rne_errors"].values()),
            "truncation mismatches",
            r["truncation_disagreements"],
        )
        assert not r["rne_errors"] and r["truncation_disagreements"] > 0
