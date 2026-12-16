"""Read the local paper index as evidence, preserving unspecified values."""

import hashlib
import json
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]


def paper(key: str) -> dict:
    index = json.loads((_ROOT / "docs/paper-inputs.json").read_text(encoding="utf-8"))
    for entry in index["papers"]:
        if entry["id"] == key:
            return entry
    raise KeyError(key)


def verify(key: str) -> bool:
    entry = paper(key)
    path = _ROOT / entry["file"]
    if not path.is_file():
        return False
    return hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
