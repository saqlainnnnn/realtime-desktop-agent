"""Provider wire formats, against a local fake server. No real API calls."""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from rtagent.cloud import GeminiProvider, GroqProvider, ProviderError
from rtagent.commands import InvalidCommand, parse_command
from rtagent.marks import Mark
from rtagent.pageserver import PageServer
from rtagent.provider import InferRequest, Stage, Usage
from test_units import FRAME


@pytest.fixture
def fake():
    state = {"status": 200, "events": [], "seen": []}

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            state["seen"].append((self.path, {k.lower(): v for k, v in self.headers.items()}, None))
            self.send_response(state["status"])
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["seen"].append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
            self.send_response(state["status"])
            self.send_header("Retry-After", "7")
            self.end_headers()
            for e in state["events"]:
                self.wfile.write(f"data: {e if isinstance(e, str) else json.dumps(e)}\n\n".encode())

        def log_message(self, *_): pass

    server = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{server.server_address[1]}/v1/"
    yield state
    server.shutdown()
    server.server_close()


def collect(cls, fake):
    async def go():
        p = cls("some/model", "secret", base_url=fake["url"])
        try:
            return [x async for x in p.stream(InferRequest(1, FRAME, "click save", True, ("move a",)))]
        finally:
            await p.aclose()
    items = asyncio.run(go())
    return ("".join(x for x in items if isinstance(x, str)),
            [x for x in items if isinstance(x, Usage)], [x.name for x in items if isinstance(x, Stage)])


def test_groq(fake):
    fake["events"] = [
        {"choices": [{"delta": {"role": "assistant", "content": ""}}]},
        {"choices": [{"delta": {"content": '{"action":'}}]},
        {"choices": [{"delta": {"content": '"done"}\n'}}]},
        {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 3,
                                  "prompt_tokens_details": {"cached_tokens": 4}}}, "[DONE]"]
    text, usage, stages = collect(GroqProvider, fake)
    assert text == '{"action":"done"}\n' and usage == [Usage(9, 3, 4)]
    assert stages == ["encode", "headers"]
    path, headers, body = fake["seen"][0]
    assert path == "/v1/chat/completions" and headers["authorization"] == "Bearer secret"
    assert body["messages"][1]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert "- move a" in body["messages"][1]["content"][1]["text"]


def test_gemini_keeps_last_usage_and_hides_thoughts(fake):
    part = lambda *p: {"candidates": [{"content": {"parts": list(p)}}]}
    fake["events"] = [
        {**part({"text": "hmm", "thought": True}), "usageMetadata": {"promptTokenCount": 9}},
        {**part({"text": '{"action":"done"}'}),
         "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 3, "thoughtsTokenCount": 2}}]
    text, usage, _ = collect(GeminiProvider, fake)
    assert text == '{"action":"done"}' and usage == [Usage(9, 5, 0)]
    path, _, body = fake["seen"][0]
    assert path == "/v1/models/some/model:streamGenerateContent?alt=sse"
    gc = body["generationConfig"]
    assert gc["temperature"] == 0 and gc["mediaResolution"] == "MEDIA_RESOLUTION_MEDIUM"
    assert gc["thinkingConfig"] == {"thinkingLevel": "minimal"}


@pytest.mark.parametrize("cls", [GroqProvider, GeminiProvider])
def test_http_errors_surface_status(cls, fake):
    fake["status"], fake["events"] = 429, ["slow down"]
    with pytest.raises(ProviderError) as e:
        collect(cls, fake)
    assert e.value.status == 429 and e.value.retry_after == "7" and "secret" not in str(e.value)


def test_warm_authenticates_and_reports_a_bad_key(fake):
    async def go():
        p = GroqProvider("some/model", "secret", base_url=fake["url"])
        try:
            await p.warm()
            fake["status"] = 401
            with pytest.raises(ProviderError):
                await p.warm()
        finally:
            await p.aclose()
    asyncio.run(go())
    path, headers, _ = fake["seen"][0]
    assert path == "/v1/models/some/model" and headers["authorization"] == "Bearer secret"


def test_make_provider_honours_base_url_and_model_env(monkeypatch):
    from rtagent.cloud import make_provider

    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("GEMINI_BASE_URL", "https://proxy.example.com")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    p = make_provider("gemini")
    try:
        assert p.model == "gemini-3.5-flash-lite"
        assert str(p._client.base_url) == "https://proxy.example.com/v1beta/"
        assert (p.width, p.quality) == (1024, 65)
    finally:
        asyncio.run(p.aclose())


def test_marks_become_pixels_and_unknown_marks_are_rejected():
    marks = {4: Mark(4, 100, 200, 200, 240)}
    c = parse_command('{"action":"click","mark":4,"label":"Save"}', FRAME, 1, 1, marks)
    assert (c.x, c.y) == (150, 220)
    for bad in ('"mark":5', '"x":150,"y":220', '"mark":"4"'):
        with pytest.raises(InvalidCommand):
            parse_command('{"action":"click","label":"Save",%s}' % bad, FRAME, 1, 1, marks)
    with pytest.raises(InvalidCommand):  # typing into whatever has focus is a guess
        parse_command('{"action":"type","text":"hi"}', FRAME, 1, 1, marks)


def test_page_server_survives_a_browser_that_disconnects(capfd):
    import socket
    import struct
    import time
    import urllib.request
    server = PageServer()
    try:
        s = socket.create_connection(server._http.server_address)
        s.sendall(b"GET /control?run=a HTTP/1.1\r\nHost: x\r\n\r\n")
        s.recv(100)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))  # reset on close
        s.close()
        time.sleep(0.1)
        body = b'{"type":"click","run":"a","target":"Archive"}'
        urllib.request.urlopen(server.url + "/event", data=body, timeout=2).read()
        assert server.of("a", "click")[0]["target"] == "Archive"
        assert "Traceback" not in capfd.readouterr().err
    finally:
        server.close()
