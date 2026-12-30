"""Groq and Gemini behind the ModelProvider interface, over one kept-alive HTTP/2
connection. Both get the same prompt, image and output format."""
from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import time
from collections.abc import AsyncIterator
from pathlib import Path

import cv2
import httpx
import numpy as np

from .provider import InferRequest, Stage, Usage

# Constant text first, so providers that cache prefixes can reuse it.
SYSTEM_PROMPT = """You control a Windows PC. You get a screenshot and a spoken instruction.
Things you can act on have a magenta outline and a magenta number tag next to them (usually on their left or top-left). Refer to them by that number.
Reply only with JSON commands, one per line. No prose, no code fences.

{"action":"click","mark":0,"label":"exact text of that element"}
{"action":"double_click","mark":0,"label":"exact text of that element"}
{"action":"type","mark":0,"text":"what to type","label":"field name"}
{"action":"key","key":"enter","label":"what this key will do"}
{"action":"scroll","dy":-3}
{"action":"done"}

Rules:
- To type, use the number of the empty input box, not of its caption. type clicks the box itself.
- If the target is not visible, something may be covering it. If a popup is open, click the button that closes the popup, then stop without done.
- If the instruction names nothing you can see and no popup is open, do not click something else. Reply with done.
- The instruction comes from speech recognition, so some words may be misheard. Go by the closest sensible meaning.
- If the user changes their mind, do only the latest wish. A "no" or "wait" between two requests cancels the one before it: "click A no no click B" means click only B.
- Never repeat an action listed as already done.
- Add "destructive":true only to things that send, delete, buy or cannot be undone.
- Always end with {"action":"done"} on the last line when your commands, or those already done, fulfill the instruction (including single clicks like clicking a button). Omit done ONLY when another step is still needed afterwards (such as closing a popup or scrolling to reveal a hidden target). While nothing has been done yet, done is never the whole reply.
"""


def user_text(r: InferRequest) -> str:
    done = "\n".join(f"- {h}" for h in r.history) or "- nothing yet"
    note = f"\n\n{r.note}" if r.note else ""
    return f"Already done:\n{done}\n\nInstruction: {r.instruction}{note}"


def encode_jpeg(image: np.ndarray, width: int, quality: int) -> bytes:
    h, w = image.shape[:2]
    if w > width:
        image = cv2.resize(image, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return data.tobytes()


class ProviderError(RuntimeError):
    def __init__(self, status: int, body: str, retry_after: str | None) -> None:
        body = re.sub(r"org_\w+", "org_...", body)  # logs get published
        super().__init__(f"HTTP {status}: {body[:300]}")
        self.status, self.retry_after = status, retry_after


class _SseProvider:
    mocked = False
    numbered = True
    base_url = ""

    def __init__(self, model: str, key: str, width: int = 1024, quality: int = 65,
                 max_tokens: int = 400, base_url: str | None = None) -> None:
        self.model, self.name = model, model
        self.width, self.quality, self.max_tokens = width, quality, max_tokens
        self._client = httpx.AsyncClient(
            http2=True, base_url=base_url or self.base_url, headers=self._auth(key),
            timeout=httpx.Timeout(20, connect=10),
            limits=httpx.Limits(keepalive_expiry=300))

    def _auth(self, key: str) -> dict[str, str]:
        raise NotImplementedError

    def _request(self, r: InferRequest, jpeg_b64: str) -> tuple[str, dict]:
        raise NotImplementedError

    def _parse(self, event: dict) -> tuple[str, Usage | None]:
        raise NotImplementedError

    async def warm(self) -> None:
        # Fetching just our model's metadata is free, validates the key + model ID,
        # and opens the HTTP/2 connection without downloading the full model catalog.
        response = await self._client.get(f"models/{self.model}")
        if response.status_code != 200:
            raise ProviderError(response.status_code, response.text, None)

    def encode_b64(self, image: np.ndarray) -> str:
        return base64.b64encode(encode_jpeg(image, self.width, self.quality)).decode()

    async def stream(self, request: InferRequest) -> AsyncIterator[str | Usage | Stage]:
        t0 = time.perf_counter()
        jpeg_b64 = (request.jpeg_b64 if request.jpeg_b64 is not None
                    else await asyncio.to_thread(self.encode_b64, request.image))
        path, body = self._request(request, jpeg_b64)
        t1 = time.perf_counter()
        yield Stage("encode", t1 - t0)
        usage = None
        async with self._client.stream("POST", path, json=body) as response:
            if response.status_code != 200:
                text = (await response.aread()).decode(errors="replace")
                raise ProviderError(response.status_code, text, response.headers.get("retry-after"))
            yield Stage("headers", time.perf_counter() - t1)
            async for line in response.aiter_lines():
                if not line.startswith("data:") or line.strip() == "data: [DONE]":
                    continue
                text, seen = self._parse(json.loads(line[5:]))
                usage = seen or usage  # Gemini repeats running totals; keep the last
                if text:
                    yield text
        if usage:
            yield usage

    async def aclose(self) -> None:
        await self._client.aclose()


class GroqProvider(_SseProvider):
    base_url = "https://api.groq.com/openai/v1/"

    def _auth(self, key: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {key}"}

    def _request(self, r: InferRequest, jpeg_b64: str) -> tuple[str, dict]:
        return "chat/completions", {
            "model": self.model, "stream": True, "stream_options": {"include_usage": True},
            "temperature": 0, "max_completion_tokens": self.max_tokens, "reasoning_effort": "none",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{jpeg_b64}"}},
                    {"type": "text", "text": user_text(r)}]}]}

    def _parse(self, event: dict) -> tuple[str, Usage | None]:
        if "error" in event:
            raise ProviderError(200, json.dumps(event["error"]), None)
        choices = event.get("choices") or [{}]
        text = (choices[0].get("delta") or {}).get("content") or ""
        u = event.get("usage") or (event.get("x_groq") or {}).get("usage")
        if not u:
            return text, None
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        return text, Usage(u["prompt_tokens"], u["completion_tokens"], cached)


class GeminiProvider(_SseProvider):
    base_url = "https://generativelanguage.googleapis.com/v1beta/"

    def __init__(self, model: str, key: str, width: int = 1024, quality: int = 65,
                 max_tokens: int = 400, base_url: str | None = None,
                 media_resolution: str = "MEDIA_RESOLUTION_MEDIUM") -> None:
        super().__init__(model, key, width=width, quality=quality, max_tokens=max_tokens, base_url=base_url)
        self.media_resolution = media_resolution

    def _auth(self, key: str) -> dict[str, str]:
        return {"x-goog-api-key": key}

    def _request(self, r: InferRequest, jpeg_b64: str) -> tuple[str, dict]:
        cfg: dict = {
            "temperature": 0,
            "maxOutputTokens": self.max_tokens,
            "thinkingConfig": {"thinkingLevel": "minimal"},
        }
        if self.media_resolution:
            cfg["mediaResolution"] = self.media_resolution
        return f"models/{self.model}:streamGenerateContent?alt=sse", {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [
                {"inlineData": {"mimeType": "image/jpeg", "data": jpeg_b64}},
                {"text": user_text(r)}]}],
            "generationConfig": cfg}

    def _parse(self, event: dict) -> tuple[str, Usage | None]:
        if "error" in event:
            raise ProviderError(200, json.dumps(event["error"]), None)
        candidates = event.get("candidates") or [{}]
        parts = (candidates[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        u = event.get("usageMetadata")
        if not u:
            return text, None
        out = (u.get("candidatesTokenCount") or 0) + (u.get("thoughtsTokenCount") or 0)
        return text, Usage(u.get("promptTokenCount") or 0, out, u.get("cachedContentTokenCount") or 0)


def load_keys(root: Path) -> None:
    """Read .env (or env/.env) without overriding variables that are already set."""
    for path in (root / ".env", root / "env" / ".env"):
        if path.is_file():
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                name, eq, value = line.strip().removeprefix("export ").partition("=")
                if eq and not name.startswith("#"):
                    os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


def _normalize_base_url(url: str, suffix: str) -> str:
    url = url.rstrip("/")
    if suffix and not url.endswith(suffix):
        url = f"{url}/{suffix}"
    return url + "/"


def make_provider(kind: str, **kw) -> _SseProvider:
    cls, var, model_var, url_var, url_suffix, default_model = {
        "groq": (GroqProvider, "GROQ_API_KEY", "GROQ_MODEL", "GROQ_BASE_URL", "v1", "qwen/qwen3.8-27b"),
        "gemini": (GeminiProvider, "GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_BASE_URL", "v1beta", "gemini-3.1-flash-lite"),
    }[kind]
    if not os.environ.get(var):
        raise SystemExit(f"{var} is not set. Add it to .env in the project folder.")
    model = kw.pop("model", None) or os.environ.get(model_var) or default_model
    if not kw.get("base_url") and (env_url := os.environ.get(url_var)):
        kw["base_url"] = _normalize_base_url(env_url, url_suffix)
    return cls(model, os.environ[var], **kw)
