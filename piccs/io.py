"""Local, atomic metadata and artifact I/O."""
import csv
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def fingerprint(path, content=True):
    path = Path(path)
    st = path.stat()
    state = dict(path=str(path.resolve()), bytes=st.st_size, mtime_ns=st.st_mtime_ns)
    if content:
        sha = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                sha.update(chunk)
        state["sha256"] = sha.hexdigest()
    return state


@contextmanager
def temporary(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_name(f".{path.stem}.{uuid4().hex}.tmp{path.suffix}")
    try:
        yield scratch
        os.replace(scratch, path)
    finally:
        scratch.unlink(missing_ok=True)


def save_json(path, value):
    with temporary(path) as scratch:
        scratch.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                           encoding="utf-8")


def save_csv(path, rows, fields=None):
    rows = list(rows)
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with temporary(path) as scratch:
        with scratch.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
