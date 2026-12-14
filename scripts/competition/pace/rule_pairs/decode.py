"""One offline batched decode in the image's own vLLM interpreter."""

import hashlib
import json
import sys
import time
from pathlib import Path


def main():
    import torch  # noqa: PLC0415 — only installed in the worker image
    import vllm  # noqa: PLC0415 — only installed in the worker image
    from transformers import AutoTokenizer  # noqa: PLC0415 — only installed in the worker image
    from vllm import LLM, SamplingParams  # noqa: PLC0415 — only installed in the worker image

    model = Path(sys.argv[1])
    t = AutoTokenizer.from_pretrained(
        model, trust_remote_code=False, local_files_only=True
    )
    print(
        "ready tokenizer",
        type(t).__name__,
        torch.cuda.get_device_name(),
        vllm.__version__,
        flush=True,
    )
    start = time.monotonic()
    engine = LLM(
        model=str(model),
        max_model_len=4096,
        max_num_seqs=96,
        moe_backend="triton",
        gpu_memory_utilization=0.82,
        enable_prefix_caching=True,
        seed=37,
        trust_remote_code=False,
        disable_log_stats=True,
    )
    eos = t.convert_tokens_to_ids("<|content_model_end_sampling|>")
    end = t.convert_tokens_to_ids("<|end_message|>")
    visible = t.convert_tokens_to_ids("<|content_text|>")
    header = t.convert_tokens_to_ids("<|message_model|>")
    assert len({eos, end, visible, header}) == 4
    path = Path(__file__).parent / "joint.json"
    requests = json.loads(path.read_text())
    report = {
        "model": model.name,
        "rows": {},
        "started_in": time.monotonic() - start,
        "gpu": torch.cuda.get_device_name(),
        "vllm": vllm.__version__,
        "inputs": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    settings = [(0.0, cap, seed) for cap in (512, 1536) for seed in (37, 43, 71)]
    for effort, cap, seed in settings:
        prompts = []
        for req in requests:
            text = t.apply_chat_template(
                req["messages"],
                tokenize=False,
                reasoning_effort=effort,
                add_generation_prompt=False,
            )
            ids = t.encode(text, add_special_tokens=False)
            assert len(ids) + cap < 4096
            prompts.append({"prompt_token_ids": ids})
        tick = time.monotonic()
        outputs = engine.generate(
            prompts,
            SamplingParams(
                temperature=0.2,
                top_p=0.95,
                max_tokens=cap,
                seed=seed,
                stop_token_ids=[eos],
                skip_special_tokens=False,
            ),
            use_tqdm=False,
        )
        records = {}
        for req, resp, pr in zip(requests, outputs, prompts, strict=True):
            choice = resp.outputs[0]
            ids = list(choice.token_ids)
            assert resp.prompt_token_ids == pr["prompt_token_ids"]
            pieces = []
            for j in range(len(ids) - 1):
                if ids[j] == header and ids[j + 1] == visible:
                    stop = next(
                        (k for k in range(j + 2, len(ids)) if ids[k] in (end, eos)),
                        len(ids),
                    )
                    pieces.append(t.decode(ids[j + 2 : stop], skip_special_tokens=True))
            records[req["id"]] = {
                "tokens": len(ids),
                "finish": choice.finish_reason,
                "answer": "\n".join(pieces),
                "input_hash": hashlib.sha256(
                    json.dumps(pr["prompt_token_ids"]).encode()
                ).hexdigest(),
                "input_len": len(pr["prompt_token_ids"]),
                "content_sections": len(pieces),
            }
        print(
            "effort",
            effort,
            len(records),
            "visible",
            sum(bool(r["answer"]) for r in records.values()),
            "seconds",
            time.monotonic() - tick,
            flush=True,
        )
        report["rows"][f"{cap}-{seed}"] = records
        Path(sys.argv[2]).write_text(json.dumps(report))
    report["elapsed_s"] = time.monotonic() - start
    Path(sys.argv[2]).write_text(json.dumps(report))


if __name__ == "__main__":
    main()
