"""Provider wire formats, against a local fake server. No real API calls."""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from rtagent.cloud import GeminiProvider, GroqProvider, ProviderError
from rtagent.commands import parse_command
from rtagent.provider import InferRequest, Stage, Usage
from test_units import FRAME


@pytest.fixture
def fake():
    state = {"status": 200, "events": [], "seen": []}

    class H(BaseHTTPRequestHandler):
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
    assert fake["seen"][0][0] == "/v1/models/some/model:streamGenerateContent?alt=sse"


@pytest.mark.parametrize("cls", [GroqProvider, GeminiProvider])
def test_http_errors_surface_status(cls, fake):
    fake["status"], fake["events"] = 429, ["slow down"]
    with pytest.raises(ProviderError) as e:
        collect(cls, fake)
    assert e.value.status == 429 and e.value.retry_after == "7" and "secret" not in str(e.value)


def test_normalised_coordinates_scale_to_pixels():
    c = parse_command('{"action":"move","x":500,"y":1000}', FRAME, 1, 1, coord_range=1000)
    assert (c.x, c.y) == (400, 599)
