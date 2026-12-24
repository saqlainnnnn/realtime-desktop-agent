"""Serves the test pages and records what really happened on them.

Success and wrong clicks are judged from these events, never from the agent."""
from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

PAGE = Path(__file__).with_name("pages") / "index.html"


class PageServer:
    def __init__(self, port: int = 0) -> None:
        self.events: list[dict] = []
        self.popups: set[str] = set()
        outer, html = self, PAGE.read_bytes()

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _reply(self, body: bytes, kind: str, status: int = 200) -> None:
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                url = urlparse(self.path)
                if url.path == "/control":
                    run = parse_qs(url.query).get("run", [""])[0]
                    self._reply(json.dumps({"popup": run in outer.popups}).encode(), "application/json")
                elif url.path == "/":
                    self._reply(html, "text/html; charset=utf-8")
                else:
                    self._reply(b"", "text/plain", 404)

            def do_POST(self) -> None:
                now = time.perf_counter()
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                outer.events.append({**json.loads(body), "t": now})
                self._reply(b"{}", "application/json")

            def log_message(self, *_) -> None:
                pass

        class Server(ThreadingHTTPServer):
            def handle_error(self, request, client_address) -> None:
                # Closing the browser resets its connections; anything else is a bug.
                if not isinstance(sys.exc_info()[1], ConnectionError):
                    super().handle_error(request, client_address)

        self._http = Server(("127.0.0.1", port), Handler)
        self._http.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._http.server_address[1]}"
        threading.Thread(target=self._http.serve_forever, daemon=True).start()

    def page(self, task: str, run: str, seed: int, **extra: str) -> str:
        more = "".join(f"&{k}={v}" for k, v in extra.items())
        return f"{self.url}/?task={task}&run={run}&seed={seed}{more}"

    def of(self, run: str, kind: str) -> list[dict]:
        return [e for e in list(self.events) if e["run"] == run and e["type"] == kind]

    def close(self) -> None:
        self._http.shutdown()
        self._http.server_close()
