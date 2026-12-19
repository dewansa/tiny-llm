import gzip
import hashlib
import json
import sys
from pathlib import Path


def audit(name):
    path = Path("raw", name + ".jsonl")
    data = (
        path.read_bytes()
        if path.exists()
        else gzip.decompress(Path(str(path) + ".gz").read_bytes())
    )
    rows = data.splitlines()
    assert data.endswith(b"\n") and len(rows) == len(
        {json.loads(line)["id"] for line in rows}
    )
    print(hashlib.sha256(data).hexdigest(), name, len(rows))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        audit(name)
