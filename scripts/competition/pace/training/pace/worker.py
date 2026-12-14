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
    requests = json.loads(Path("/tmp/prompts.json").read_text())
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
    thinking = t.convert_tokens_to_ids("<|content_thinking|>")
    archive = {}
    public = {}
    for key, effort in enumerate(("none", "high")):
        subset = requests[key::2]
        prepared = []
        for r in subset:
            system = "Be economical. Check the key edge case once, then give a correct, compact final answer in the requested format. Avoid repeated analysis."
            text = t.apply_chat_template(
                [{"role": "system", "content": system}] + r["messages"],
                tokenize=False,
                reasoning_effort=effort,
                add_generation_prompt=False,
            )
            prepared.append(
                {"prompt_token_ids": t.encode(text, add_special_tokens=False)}
            )
        outputs = engine.generate(
            prepared,
            SamplingParams(
                temperature=0.65,
                top_p=0.95,
                n=3,
                max_tokens=768,
                seed=83 + key,
                stop_token_ids=[eos],
                skip_special_tokens=False,
            ),
            use_tqdm=False,
        )
        for r, out, prompt in zip(subset, outputs, prepared, strict=True):
            assert (
                out.prompt_token_ids == prompt["prompt_token_ids"]
                and len(out.outputs) == 3
            )
            for i, choice in enumerate(out.outputs):
                ids = list(choice.token_ids)
                if choice.finish_reason != "stop":
                    continue
                if ids and ids[-1] == eos:
                    ids.pop()
                if not ids or ids[-1] != end:
                    continue
                sections = {}
                offset = 0
                while (
                    offset + 2 < len(ids)
                    and ids[offset] == header
                    and ids[offset + 1] in (visible, thinking)
                ):
                    stop = ids.index(end, offset + 2)
                    kind = ids[offset + 1]
                    if kind in sections:
                        break
                    sections[kind] = t.decode(
                        ids[offset + 2 : stop], skip_special_tokens=False
                    )
                    offset = stop + 1
                if offset != len(ids) or not sections.get(visible, "").strip():
                    continue
                uid = r["key"] + "#" + str(i)
                archive[uid] = {
                    "role": "assistant",
                    "reasoning_content": sections.get(thinking, ""),
                    "content": sections[visible],
                }
                public[uid] = {
                    "key": r["key"],
                    "kind": r["kind"],
                    "effort": effort,
                    "answer": sections[visible],
                    "tokens": len(ids) + 1,
                    "native": bool(sections.get(thinking, "").strip()),
                }
        print(
            effort,
            "valid outputs so far",
            len(public),
            "seconds",
            time.monotonic() - start,
            flush=True,
        )
    assert len(public) > 200
    data = json.dumps(archive, ensure_ascii=False)
    directory = Path("/vault/pace-01")
    directory.mkdir(exist_ok=True)
    (directory / "pool.json").write_text(data)
    Path("/tmp/answers.json").write_text(
        json.dumps(
            {
                "sha": hashlib.sha256(data.encode()).hexdigest(),
                "gpu": torch.cuda.get_device_name(),
                "engine": vllm.__version__,
                "candidates": public,
            }
        )
    )


if __name__ == "__main__":
    main()
