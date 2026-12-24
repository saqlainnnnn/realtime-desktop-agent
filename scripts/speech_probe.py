"""How long after you stop talking do we have the words?

Plays recordings to Smallest at speaking speed. All times are measured from the
last loud moment in the recording.

    python scripts/speech_probe.py clip.wav [more.wav ...]
"""
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rtagent.cloud import load_keys  # noqa: E402
from rtagent.speech import CHUNK_BYTES, CHUNK_MS, Endpointer, make_speech, read_wav, replay  # noqa: E402
from rtagent.state import _words  # noqa: E402

SILENCE_MS = 300


async def probe(path: Path) -> dict:
    chunks = read_wav(path) + [bytes(CHUNK_BYTES)] * (1500 // CHUNK_MS)
    texts, raw, t = [], [], {}
    began = time.perf_counter()
    speech = make_speech(lambda text, final: texts.append((time.perf_counter(), text, final)),
                         on_message=lambda m: raw.append((time.perf_counter(), m)))
    async with speech:
        t["connect"] = time.perf_counter() - began
        ends, turns = Endpointer(SILENCE_MS), []
        async for chunk in replay(chunks):
            await speech.send(chunk)
            event = ends.feed(chunk)
            if event == "end":
                now = time.perf_counter()
                turns.append((now - SILENCE_MS / 1000, now))
                await speech.finalize()
        deadline = time.perf_counter() + 3
        while sum(f for *_, f in texts) < len(turns) and time.perf_counter() < deadline:
            await asyncio.sleep(0.01)
    print(f"\n{path.name}: connected in {t['connect'] * 1000:.0f} ms, {len(turns)} turn(s)")
    previous, out = 0.0, []
    for stopped, asked in turns:
        final = next(((at, x) for at, x, f in texts if f and at > asked), None)
        if not final:
            print("  no final text arrived")
            continue
        same = [at for at, x, f in texts if previous < at <= final[0] and _words(x) == _words(final[1])]
        r = {"text": final[1], "words_ready_ms": round((same[0] - stopped) * 1000),
             "final_ms": round((final[0] - stopped) * 1000), "finalize_took_ms": round((final[0] - asked) * 1000),
             "partials": [(round((at - stopped) * 1000), x) for at, x, f in texts if previous < at < final[0] and not f]}
        previous = final[0]
        out.append(r)
        print(f'  "{r["text"]}"\n  right words first seen {r["words_ready_ms"]} ms after speech ended; '
              f'final text at {r["final_ms"]} ms ({SILENCE_MS} ms of that is waiting for silence, '
              f'{r["finalize_took_ms"]} ms is Smallest)')
        print("  partials:", r["partials"])
    return {"clip": path.name, **t, "turns": out, "messages": [m for _, m in raw]}


async def main() -> None:
    load_keys(ROOT)
    results = [await probe(Path(a)) for a in sys.argv[1:]]
    out = ROOT / "runs" / f"speech-{time.strftime('%m%d-%H%M%S')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")


asyncio.run(main())
