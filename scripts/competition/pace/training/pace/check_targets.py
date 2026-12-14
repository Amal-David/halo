"""Validate the training examples using Halo's tokenizer and completion mask before fitting."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import torch
from prepare import grams
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from halo.data.completion_spans import (
    mask_batch_to_completion_spans,
    resolve_span_bounds,
)
from halo.data.pipeline.text_rows import tokenize_training_row
from halo.data.turn_markers import resolve_eos_token_ids

parent = Path(sys.argv[1])
dest = Path(sys.argv[2])
selection = json.loads(Path("/tmp/selection.json").read_text())
held = set(json.loads(Path("/tmp/holdout-hashes.json").read_text()))
raw = (dest / "pool.json").read_bytes()
assert hashlib.sha256(raw).hexdigest() == selection["pool_sha256"]
pool = json.loads(raw)
rows = []
for rec in selection["records"]:
    a = pool[rec["uid"]]
    assert (
        a["reasoning_content"].strip()
        and hashlib.sha256(a["content"].encode()).hexdigest() == rec["answer_hash"]
    )
    row = {"effort": rec["effort"], "messages": rec["messages"] + [a]}
    for m in row["messages"]:
        for text in (m["content"], m.get("reasoning_content", "")):
            assert not any(
                hashlib.sha256(s.encode()).hexdigest() in held for s in grams(text)
            ), rec["uid"]
    rows.append(row)
assert len(rows) == 320
tok = AutoTokenizer.from_pretrained(parent, local_files_only=True)
tok.pad_token = "<|endoftext|>"
config = AutoConfig.from_pretrained(parent, local_files_only=True)
gen = GenerationConfig.from_pretrained(parent, local_files_only=True)
marker = "<|message_model|>"
header, end, think, text = [
    tok.convert_tokens_to_ids("<|" + s + "|>")
    for s in ("message_model", "end_message", "content_thinking", "content_text")
]
assert len({header, end, think, text}) == 4
variants = []
for close in (None, "<|end_message|>"):
    if close:
        tok.eos_token = close
    eos = resolve_eos_token_ids(tok, config, gen)
    bounds = resolve_span_bounds(tok, marker, eos)
    counts = Counter()
    sizes = []
    for row in rows:
        enc = tokenize_training_row(
            row,
            tok,
            eos,
            conversation_field="messages",
            reasoning_effort_field="effort",
        )
        ids = list(enc["input_ids"])
        sizes.append(len(ids))
        t = torch.tensor([ids])
        labels = mask_batch_to_completion_spans(
            {"input_ids": t, "labels": t.clone()},
            [header],
            eos,
            False,
            marker,
            tokenizer=tok,
            span_bounds=bounds,
        )["labels"][0].tolist()
        counts["tokens_supervised"] += sum(y != -100 for y in labels)
        first = ids.index(header)
        counts["masked_prompts"] += int(all(y == -100 for y in labels[:first]))
        for label, token in [("reasoning", think), ("answers", text)]:
            starts = [
                j + 2 for j in range(len(ids) - 1) if ids[j : j + 2] == [header, token]
            ]
            if not starts:
                continue
            j = starts[-1]
            k = ids.index(end, j)
            if j < k and labels[j:k] == ids[j:k]:
                counts[label] += 1
        if len(row["messages"]) > 2:
            after = ids.index(end, first) + 1
            nxt = ids.index(header, after)
            assert all(y == -100 for y in labels[after + 1 : nxt]), (
                "follow-up leaked into labels"
            )
    item = dict(
        counts,
        eos_override=close,
        eos_ids=sorted(eos),
        max_length=max(sizes),
        tokens=sum(sizes),
    )
    print(item, flush=True)
    variants.append(item)
    if all(counts[k] == len(rows) for k in ("masked_prompts", "reasoning", "answers")):
        break
else:
    raise RuntimeError("Missing completion spans, training refused")
assert max(sizes) < 1536
data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
Path("/tmp/train.jsonl").write_text(data)
(dest / "train.jsonl").write_text(data)
(dest / "coverage.json").write_text(json.dumps(variants, indent=2))
