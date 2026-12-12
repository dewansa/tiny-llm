"""Fetch pinned original TinyStories training shards. Reuse our split and BPE recipe."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import prepare

DATASET = "roneneldan/TinyStories"


def download(root, revision=None, pilot_only=False, prefix_end=22000):
    root.mkdir(exist_ok=True, parents=True)
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(
        total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
    api = f"https://huggingface.co/api/datasets/{DATASET}"
    if revision:
        api += "/revision/" + revision
    response = session.get(api, timeout=60)
    response.raise_for_status()
    repo = response.json()
    if revision and repo["sha"] != revision:
        raise ValueError("Use a full dataset commit hash matching the requested revision")
    base = f"https://huggingface.co/datasets/{DATASET}/resolve/{repo['sha']}/"
    paths = sorted(item["rfilename"] for item in repo["siblings"]
                   if item["rfilename"].startswith("data/train-") and
                   item["rfilename"].endswith(".parquet"))
    if len(paths) < 3:
        raise ValueError("Expected three or more source shards")
    print("Revision", repo["sha"], flush=True)

    def fetch(i):
        path = root/f"{i:02}.parquet"
        with session.get(base + paths[i], stream=True, timeout=150) as r:
            r.raise_for_status()
            with path.with_suffix(".part").open("wb") as f:
                for chunk in r.iter_content(1024*1024):
                    f.write(chunk)
        path.with_suffix(".part").replace(path)
        print("Downloaded", paths[i], path.stat().st_size, flush=True)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch, range(3)))
    prepare.MIRROR = base
    if pilot_only:
        # Match the full document shuffle and tokenizer, pack only the needed prefix.
        texts, hashes = prepare.get_stories(root, 3)
        tok = prepare.fit(texts[4000:16000], 4096)
        tok.save(str(root/"tokenizer.json"))
        prepare.pack(root/"validation.bin", tok, texts[:2000])
        prepare.pack(root/"train.bin", tok, texts[4000:prefix_end])
        return hashes
    prepare.prepare(root, 3, 4096)
    manifest = root/"manifest.json"
    meta = json.loads(manifest.read_text())
    meta.update(revision=repo["sha"], files=paths[:3])
    manifest.write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision")
    parser.add_argument("--root", type=Path, default=Path("gpu_data"))
    opts = parser.parse_args()
    download(opts.root, opts.revision)
