#!/usr/bin/env bash
# Call inside the Halo 1.3.1 image with read-only parent and dataset snapshots.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
parent="${1:?local v2b directory}"
data="${2:?local training JSONL}"
out="${3:?new scratch output directory}"
mkdir "$out"
python - "$here" "$parent" "$data" "$out" <<'PY'
import hashlib, json, sys, yaml
from pathlib import Path
here,parent,data,out=map(Path,sys.argv[1:])
r=json.loads((here.parents[2]/"competition/evidence/pace/pace-train.json").read_text())
assert hashlib.sha256(data.read_bytes()).hexdigest()==r["data"]
cfg=yaml.safe_load((here/"sft.yaml").read_text())
assert cfg==r["recipe"]
cfg.update(model_name_or_path=str(parent.resolve()),dataset=[str(data.resolve())],output_dir=str(out.resolve()/"adapter"))
(out/"train.yaml").write_text(yaml.safe_dump(cfg))
PY
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python scripts/training/sft.py "$out/train.yaml"
python scripts/after_training/merge_peft_adapters.py --adapter_dir "$out/adapter/checkpoint-40" --output_dir "$out/model" --streaming
for asset in tokenizer_config.json tokenizer.json special_tokens_map.json generation_config.json chat_template.jinja; do
    cp "$parent/$asset" "$out/model/$asset"
done
