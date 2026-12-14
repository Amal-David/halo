"""Rebuild the optional Linux x86-64 component libraries from the adjacent published sources."""

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    manifest = {}
    for name, folder, files, flags in [
        ("inkling", ROOT, ["bpe.c", "unicode.c", "parallel.c"], ["-O3", "-flto", "-fno-semantic-interposition"]),
        ("pages", ROOT.parent / "parquet_native", ["parquet_pages_native.c"], ["-O3", "-pthread"]),
    ]:
        command = ["cc", *flags, "-std=c11", "-shared", "-fPIC", "-Wl,--build-id=none", *files, "-o", name + ".so"]
        subprocess.run(command, cwd=folder, check=True)
        names = files + (["unicode_table.h"] if name == "inkling" else [])

        def sha(p):
            return hashlib.sha256(p.read_bytes()).hexdigest()

        manifest[name] = {
            "source_sha256": {f: sha(folder / f) for f in names},
            "library_sha256": sha(folder / (name + ".so")),
            "command": command,
        }
    (ROOT / "build-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
