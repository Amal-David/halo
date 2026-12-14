"""Download pinned input data only. All model weights stay in Modal."""

import gzip
import hashlib
import json
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
refs = root / "refs"
prefix = "https://huggingface.co/datasets/"
urls = {
    "a1.jsonl": prefix
    + "ayushchinmay/inkling2-v2b-sft-data/resolve/9b58b1f0ec700521b43db4fe7d007ae3bd49ee00/data-a1/train.jsonl",
    "v2.jsonl": prefix
    + "ayushchinmay/inkling2-v2b-sft-data/resolve/9b58b1f0ec700521b43db4fe7d007ae3bd49ee00/data-v2/train.jsonl",
    "mbpp-test.parquet": prefix
    + "google-research-datasets/mbpp/resolve/4bb6404fdc6cacfda99d4ac4205087b89d32030c/full/test-00000-of-00001.parquet",
    "mbpp-validation.parquet": prefix
    + "google-research-datasets/mbpp/resolve/4bb6404fdc6cacfda99d4ac4205087b89d32030c/full/validation-00000-of-00001.parquet",
    "mbpp-train.parquet": prefix
    + "google-research-datasets/mbpp/resolve/4bb6404fdc6cacfda99d4ac4205087b89d32030c/full/train-00000-of-00001.parquet",
    "plus.jsonl": prefix
    + "evalplus/humanevalplus/resolve/d32357cf319e50e9c8d8dab5ea876c72b0fd321b/test.jsonl",
    "crux.jsonl": prefix
    + "cruxeval-org/cruxeval/resolve/b96af0450242eb4da433032b90998f25588a5d0f/test.jsonl",
    "plusinputs.gz": "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz",
    "mbppplus.gz": "https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz",
    "peer.json": "https://raw.githubusercontent.com/ayushchinmay/halo/197d1151696144d8ba771ff28ddf71cee5fb112d/competition/inkling2/runs/final_package/CANONICAL_SCORES.json",
}


def main():
    refs.mkdir(exist_ok=True)
    hashes = json.loads((root / "integrity.json").read_text())["hashes"]
    hashes["mbpp-validation.parquet"] = json.loads((root / "pace/fresh-plan.json").read_text())["source_sha"]
    for name, url in urls.items():
        path = refs / name
        if not path.exists():
            blob = subprocess.check_output(["curl", "-fsSL", "--retry", "2", url])
            if hashlib.sha256(blob).hexdigest() != hashes[name]:
                raise ValueError(name)
            path.write_bytes(blob)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[name]
        if path.suffix == ".gz":
            data = gzip.decompress(path.read_bytes())
            assert hashlib.sha256(data).hexdigest() == hashes[path.stem + ".jsonl"]
            path.with_suffix(".jsonl").write_bytes(data)
    records = [
        json.loads(line) for line in (refs / "crux.jsonl").read_text().splitlines()
    ]
    prompts = [
        {
            "id": item["id"],
            "messages": [
                {
                    "role": "user",
                    "content": "Read this Python function and predict the return value for the given call. Reply with only the result as a Python literal. Quote strings. No Markdown, assertions or explanation.\n\n"
                    + item["code"]
                    + "\n\nf("
                    + item["input"]
                    + ")",
                }
            ],
        }
        for item in records
    ]
    body = json.dumps(prompts, ensure_ascii=False, indent=2) + "\n"
    out = root / "crux-prompts.json"
    if out.exists():
        assert out.read_text() == body
    out.write_text(body)


if __name__ == "__main__":
    main()
