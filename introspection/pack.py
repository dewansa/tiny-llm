"""Freeze completed shards, skipping partial writes. Raw JSONL stays available for resume."""

import gzip
import json
import sys
from pathlib import Path


def pack(name, count):
    p = Path("raw", name + ".jsonl")
    data = p.read_bytes()
    assert data.endswith(b"\n") and data.count(b"\n") == count
    assert len({json.loads(line)["id"] for line in data.splitlines()}) == count
    Path(str(p) + ".gz").write_bytes(gzip.compress(data, compresslevel=6, mtime=0))


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        name, n = arg.split("=")
        pack(name, int(n))
