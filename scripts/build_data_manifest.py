"""Write a relative-path SHA-256 manifest for the public data directory."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TARGET = DATA / "SHA256SUMS.json"


def main() -> None:
    files = sorted(path for path in DATA.rglob("*") if path.is_file() and path != TARGET)
    manifest = {
        path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files
    }
    TARGET.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(manifest)} data-file hashes to {TARGET.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
