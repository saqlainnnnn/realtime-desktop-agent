"""Streaming speech to text with Smallest Pulse, and end-of-speech detection."""
from __future__ import annotations

import asyncio
import json
import os
import time
import wave
from collections import deque
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlencode

import numpy as np

RATE = 16000  # samples a second, 16-bit mono
CHUNK_MS = 20
CHUNK_BYTES = RATE * CHUNK_MS // 1000 * 2
URL = "wss://api.smallest.ai/waves/v1/stt/live"


class Endpointer:
    """Decides when speech starts and ends, from loudness against the room's own noise.

    We do this ourselves because the service delays its finals on purpose."""

    def __init__(self, silence_ms: int = 300, start_ms: int = 60, ratio: float = 3.0,
                 floor: float = 120.0) -> None:
        self._need_silence, self._need_start = silence_ms // CHUNK_MS, start_ms // CHUNK_MS
        self._ratio, self._floor = ratio, floor
        self._recent: deque[float] = deque(maxlen=2000 // CHUNK_MS)
        self._loud = self._quiet = 0
        self.speaking = False

    def feed(self, chunk: bytes) -> str:
        """Returns "start", "end" or ""."""
        level = float(np.sqrt(np.mean(np.frombuffer(chunk, "<i2").astype(np.float32) ** 2)))
        self._recent.append(level)
        # The quietest tenth of the last 2 s is the room, even while someone talks.
        noise = float(np.percentile(self._recent, 10))
        if level > max(self._floor, noise * self._ratio):
            self._loud, self._quiet = self._loud + 1, 0
        else:
            self._loud, self._quiet = 0, self._quiet + 1
        if not self.speaking and self._loud >= self._need_start:
            self.speaking = True
            return "start"
        if self.speaking and self._quiet >= self._need_silence:
            self.speaking = False
            return "end"
        return ""


class SmallestSpeech:
    """One open connection. on_text(text, final) gets the whole utterance so far."""

    def __init__(self, key: str, on_text: Callable[[str, bool], None],
                 on_message: Callable[[dict], None] = lambda m: None, url: str = URL) -> None:
        self._key, self._on_text, self._on_message, self._url = key, on_text, on_message, url
        self._done = ""  # text of segments the service has already closed
        self._latest = ""

    async def __aenter__(self) -> SmallestSpeech:
        import websockets
        query = urlencode({"model": "pulse", "language": "en", "encoding": "linear16",
                           "sample_rate": RATE})
        self._ws = await websockets.connect(
            f"{self._url}?{query}", additional_headers={"Authorization": f"Bearer {self._key}"})
        self._reader = asyncio.create_task(self._read())
        return self

    async def __aexit__(self, *_) -> None:
        self._reader.cancel()
        await asyncio.gather(self._reader, return_exceptions=True)
        await self._ws.close()

    async def send(self, chunk: bytes) -> None:
        if self._reader.done():  # surface a dropped connection instead of talking to nobody
            self._reader.result()
            raise ConnectionError("speech connection closed")
        await self._ws.send(chunk)

    async def finalize(self) -> None:
        await self._ws.send('{"type":"finalize"}')

    async def _read(self) -> None:
        async for raw in self._ws:
            m = json.loads(raw)
            self._on_message(m)
            if m.get("type") == "error" or m.get("status") == "error":
                raise RuntimeError(f"speech service: {str(m)[:300]}")
            if m.get("type", "transcription") != "transcription":
                continue
            text = " ".join((self._done + " " + (m.get("transcript") or "")).split())
            if m.get("from_finalize"):
                self._done = self._latest = ""
                if text:
                    self._on_text(text, True)
            else:
                if m.get("is_final"):
                    self._done = text
                if text and text != self._latest:
                    self._latest = text
                    self._on_text(text, False)


def make_speech(on_text: Callable[[str, bool], None], **kw) -> SmallestSpeech:
    key = os.environ.get("SMALLEST_API_KEY")
    if not key:
        raise SystemExit("SMALLEST_API_KEY is not set. Add it to .env in the project folder.")
    return SmallestSpeech(key, on_text, **kw)


def read_wav(path: Path) -> list[bytes]:
    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (RATE, 1, 2):
            raise ValueError(f"{path} must be 16 kHz, mono, 16-bit")
        data = w.readframes(w.getnframes())
    return [data[i:i + CHUNK_BYTES] for i in range(0, len(data) - CHUNK_BYTES + 1, CHUNK_BYTES)]


async def replay(chunks: list[bytes]):
    """Yield chunks at the speed they were spoken."""
    began = time.perf_counter()
    for i, chunk in enumerate(chunks):
        await asyncio.sleep(max(0.0, began + (i + 1) * CHUNK_MS / 1000 - time.perf_counter()))
        yield chunk


async def microphone():
    import sounddevice
    loop, queue = asyncio.get_running_loop(), asyncio.Queue()  # audio must not be dropped
    with sounddevice.RawInputStream(
            samplerate=RATE, channels=1, dtype="int16", blocksize=CHUNK_BYTES // 2,
            callback=lambda data, *_: loop.call_soon_threadsafe(queue.put_nowait, bytes(data))):
        while True:
            yield await queue.get()
