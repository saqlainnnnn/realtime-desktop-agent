import asyncio
import json

import numpy as np
import pytest
import websockets

from rtagent.speech import CHUNK_BYTES, Endpointer, SmallestSpeech


def sound(ms, level, seed=0):
    n = CHUNK_BYTES // 2
    noise = np.random.default_rng(seed).normal(0, level, (ms // 20, n))
    return [c.clip(-32768, 32767).astype("<i2").tobytes() for c in noise]


@pytest.mark.parametrize("room", [5, 150])  # a quiet room, and a noisy one
def test_endpointer_finds_speech_and_ignores_short_gaps(room):
    e, events = Endpointer(silence_ms=300), []
    audio = sound(1000, room) + sound(600, 3000) + sound(200, room) + sound(400, 3000) + sound(600, room)
    for i, chunk in enumerate(audio):
        if event := e.feed(chunk):
            events.append((event, i * 20))
    assert [x for x, _ in events] == ["start", "end"]
    assert 1000 <= events[0][1] <= 1100 and 2480 <= events[1][1] <= 2540


def test_endpointer_ignores_a_click():
    e = Endpointer()
    assert not any(e.feed(c) for c in sound(500, 10) + sound(40, 8000) + sound(500, 10))


def talk(messages, sends):
    """Run the client against a fake service that answers finalize with `messages`."""
    seen, got = [], []

    async def service(ws):
        seen.append(ws.request.headers["Authorization"])
        async for m in ws:
            if isinstance(m, str) and json.loads(m)["type"] == "finalize":
                for reply in messages:
                    await ws.send(json.dumps({"type": "transcription", **reply}))

    async def go():
        async with websockets.serve(service, "127.0.0.1", 0) as server:
            url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            async with SmallestSpeech("secret", lambda t, f: got.append((t, f)), url=url) as s:
                await s.send(bytes(CHUNK_BYTES))
                for _ in range(sends):
                    await s.finalize()
                await asyncio.sleep(0.1)
                await s.send(bytes(CHUNK_BYTES))
    asyncio.run(go())
    assert seen == ["Bearer secret"]
    return got


def test_messages_become_segments_and_finalize_sends_silence_first():
    got = talk([{"transcript": "set the", "is_final": False}, {"transcript": " Set the name", "is_final": True},
                {"transcript": "", "is_final": True, "from_finalize": True}], 1)
    assert got == [("set the", "partial"), ("Set the name", "final"), ("", "finalized")]


def test_service_errors_are_not_swallowed():
    with pytest.raises(RuntimeError, match="no credit"):
        talk([{"type": "error", "message": "no credit"}], 1)


@pytest.mark.parametrize("spoken", [True, False])
def test_recorder_stops_on_enter_not_on_a_pause(spoken, monkeypatch, tmp_path):
    import threading

    from rtagent import record
    level, enter, presses = 3000 if spoken else 0, threading.Event(), []
    audio = sound(200, 5) + sound(400, level) + sound(4000, 5) + sound(400, level) + sound(400, 5)

    async def mic():
        for i, chunk in enumerate(audio * 2):
            if i == len(audio):
                enter.set()
                await asyncio.sleep(0.1)
            yield chunk

    def press(_):
        presses.append(1)
        if len(presses) == 2:
            enter.wait(5)
    monkeypatch.setattr(record, "microphone", mic)
    monkeypatch.setattr(record, "ROOT", tmp_path)
    monkeypatch.setattr("builtins.input", press)
    asyncio.run(record.record(5))
    path = tmp_path / "runs" / "clips" / "5.wav"
    assert path.exists() == spoken
    if spoken:  # both halves, across a four-second pause
        assert abs(path.stat().st_size - (len(audio) - 9) * CHUNK_BYTES) < 3 * CHUNK_BYTES
