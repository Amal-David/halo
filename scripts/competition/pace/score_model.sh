#!/usr/bin/env bash
# Use a GPU host with the pinned vLLM image and a clean EvalPlus source checkout.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
model="$(cd "${1:?model directory}" && pwd)"
checker="$(cd "${2:?EvalPlus source directory}" && pwd)"
out="${3:?new output directory on scratch storage}"
test "$(git -C "$checker" rev-parse HEAD)" = 26d6d00bb1fd0fa37f39c99d5290da67891d1c5e
test -z "$(git -C "$checker" status --porcelain)"
mkdir "$out"
out="$(cd "$out" && pwd)"
image=vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e
docker run --rm --gpus 1 --network none --shm-size=16g --entrypoint /usr/bin/python3 \
  -e VLLM_NO_USAGE_STATS=1 -e HF_HUB_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  -v "$model:/model:ro" -v "$here/decode.py:/task/decode.py:ro" -v "$here/joint.json:/task/joint.json:ro" -v "$out:/out" \
  "$image" /task/decode.py /model /out/answers.json
docker run --rm --network none --cpus 4 --memory 12G --pids-limit 256 --cap-drop ALL --security-opt=no-new-privileges \
  -e PYTHONPATH=/checker -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
  -v "$checker/evalplus:/checker/evalplus:ro" -v "$here:/task:ro" -v "$out/answers.json:/answers.json:ro" \
  --entrypoint /usr/bin/python3 "$image" /task/score.py /answers.json > "$out/score.json"
python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["mean"])' "$out/score.json"
