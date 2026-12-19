"""Standalone archive integrity and intervention-design checks (standard library only)."""

import gzip
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


def verify(write=False):
    info = {}
    words = {}
    main = {}
    relay = {}
    blocks = defaultdict(list)
    for f in sorted(Path("raw").glob("*.jsonl.gz")):
        name = f.name.split(".")[0]
        h = hashlib.sha256()
        ids = set()
        vocab = set()
        trial = defaultdict(set)
        with gzip.open(f, "rb") as stream:
            for line in stream:
                h.update(line)
                b = json.loads(line)
                assert b["id"] not in ids and line.endswith(b"\n")
                ids.add(b["id"])
                z = b["z"]
                assert len(z) == len(b["labels"].split()) and all(map(math.isfinite, z))
                assert max(z) <= b["lse"] + 1e-5
                if "y" in b:
                    assert 0 <= b["y"] < len(z)
                vocab.add(b["word"])
                if (
                    name in ("main", "new", "cache", "local", "scale")
                    and b.get("arm") != "oracle"
                ):
                    key = (
                        b["j"],
                        b.get("t"),
                        b["m"],
                        b["mode"],
                        b.get("kind"),
                        b.get("cue"),
                        b.get("arm"),
                    )
                    trial[key].add((b["digest"], b["i"]))
                if name == "main":
                    k = (b["j"], b["t"], b["m"], b["i"])
                    pred = z.index(max(z))
                    target = int(b["code"][b["i"]]) - 1
                    if b["mode"] == "direct":
                        main[k] = pred
                    elif b["mode"] == "relay":
                        relay[k, b["cue"]] = pred == target
                    elif b["mode"] == "lookup":
                        assert b["y"] == target
                        blocks[b["j"]].append(int(pred == target))
        for t in trial.values():
            assert (
                len(t) == 4
                and len({x[0] for x in t}) == 1
                and {x[1] for x in t} == set(range(4))
            ), (name, t)
        words[name] = vocab
        info[name] = {"rows": len(ids), "sha256_uncompressed": h.hexdigest()}
    assert len(main) == 6144 and len(relay) == 30720
    assert sum(int(pred == k[-1]) for k, pred in main.items()) == 2326
    assert sum(sum(g) for g in blocks.values()) == 1492
    assert sum(relay[k, "ABCD"[pred]] for k, pred in main.items()) == 2318
    assert (
        len(words["testpool"]) == 6400
        and len(words["main"]) == 192
        and len(words["cache_bank"]) == 2048
    )
    assert words["main"] <= words["testpool"] and words["new"] <= words["cache_bank"]
    assert not (
        words["testpool"] & words["cache_bank"] or words["devpool"] & words["testpool"]
    )
    if write:
        Path("manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    else:
        assert info == json.loads(Path("manifest.json").read_text())
    print(
        len(info),
        "shards,",
        sum(x["rows"] for x in info.values()),
        "unique within-shard trial IDs. Checks passed.",
    )


if __name__ == "__main__":
    verify("--write" in sys.argv)
