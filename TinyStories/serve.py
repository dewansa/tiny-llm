"""A localhost-only prediction server with an offline-capable classroom interface."""
import argparse
import json
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch
from tokenizers import Tokenizer

from generate import load, sample


@lru_cache(maxsize=1)
def model_at(name, step):
    folder = Path("extended") if step == 65536 else args.root
    return load(folder / name / f"{step}.pt")


class Lab(BaseHTTPRequestHandler):
    def reply(self, body, mime, code=200):
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.reply(Path("Playground.html").read_bytes(), "text/html")
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        origin = f"http://127.0.0.1:{args.port}"
        if (self.path != "/predict" or length > 8192 or self.headers.get("Origin") != origin
                or self.headers.get("Content-Type") != "application/json"):
            return self.send_error(403)
        try:
            d = json.loads(self.rfile.read(length))
            if d["model"] not in ("small","medium","large"):
                raise ValueError("Bad model")
            model = model_at(d["model"], int(d["step"]))
            result = sample(model, tokenizer, d["prompt"][:800], int(d["count"]),
                            float(d["temperature"]), int(d["k"]), int(d["seed"]))
            self.reply(json.dumps(result).encode(), "application/json")
        except (KeyError, FileNotFoundError, TypeError, ValueError, RuntimeError) as e:
            self.reply(json.dumps({"message":str(e)}).encode(), "application/json", 400)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs"))
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    torch.set_num_threads(2)
    tokenizer = Tokenizer.from_file(str(args.root/"tokenizer.json"))
    server = HTTPServer(("127.0.0.1", args.port), Lab)
    print(f"Open http://127.0.0.1:{args.port} in your browser. Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
