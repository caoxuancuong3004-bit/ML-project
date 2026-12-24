"""Local web page for src.predict: paste a message, see the verdict and what drove it.

Owner: Cường
Usage: python -m src.demo [--port 8000]

Listens on this computer only. Messages are scored in memory: never stored, logged or sent out.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from src.predict import MIN_CHARS, Detector, load

PAGE = Path(__file__).with_name("demo.html")
MAX_CHARS = 2000
MAX_BYTES = 1_000_000


class Handler(BaseHTTPRequestHandler):
    server: DemoServer

    def do_GET(self) -> None:
        if self.path == "/":
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/report":
            self._json(200, {**self.server.detector.report, "min_chars": MIN_CHARS})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path != "/score":
            return self._json(404, {"error": "not found"})
        try:
            size = int(self.headers.get("Content-Length") or 0)
            if not 0 <= size <= MAX_BYTES:
                raise ValueError("bad Content-Length")
            text = json.loads(self.rfile.read(size))["text"].strip()
        except (ValueError, KeyError, TypeError, AttributeError):
            return self._json(400, {"error": 'send {"text": "..."}'})
        if not 0 < len(text) <= MAX_CHARS:
            return self._json(400, {"error": f"send 1 to {MAX_CHARS} characters"})
        self._json(200, self.server.detector.explain(text))

    def _json(self, status: int, obj: dict) -> None:
        self._send(status, json.dumps(obj).encode(), "application/json")

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


class DemoServer(ThreadingHTTPServer):
    def __init__(self, detector: Detector, port: int) -> None:
        super().__init__(("127.0.0.1", port), Handler)
        self.detector = detector


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    server = DemoServer(load(), a.port)
    print(f"Open http://localhost:{a.port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
