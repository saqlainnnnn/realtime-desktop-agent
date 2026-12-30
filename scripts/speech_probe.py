"""How long after you stop talking does the agent have its instruction?

Plays recordings through the real listen loop and Smallest, at speaking speed.
No vision model and no mouse. Times are measured from the last loud moment.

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
from rtagent.listen import listen  # noqa: E402
from rtagent.speech import CHUNK_BYTES, CHUNK_MS, read_wav, replay  # noqa: E402
from rtagent.state import AgentState  # noqa: E402


async def probe(path: Path) -> dict:
    state = AgentState()
    await listen(state, replay(read_wav(path) + [bytes(CHUNK_BYTES)] * (2000 // CHUNK_MS)))
    lines, stopped, actions = [], None, []
    for e in state.events:
        if e["event"] == "speech_end":
            stopped = e["stopped_at"]
        if e["event"] in {"intent", "incomplete", "cancelled"} and stopped:
            ms = round((e["t"] - stopped) * 1000)
            if e.get("final"):
                actions.append((ms, e["text"]))
                lines.append(f"  ACT      {ms:5} ms after speech  {e['text']!r}")
            elif e["event"] != "intent":
                lines.append(f"  {e['event']:8} {ms:5} ms after speech  {e.get('text', '')!r}")
    stats = next((e for e in state.events if e["event"] == "audio_stats"), None)
    bytes_note = (f" | audio sent {stats['bytes_sent']:,}/{stats['bytes_total']:,} B "
                  f"({100 * stats['bytes_sent'] / max(1, stats['bytes_total']):.0f}%)" if stats else "")
    print("\n".join([f"\n{path.name}: {sum(e['event'] == 'speech_end' for e in state.events)} stretch(es) of speech{bytes_note}"] + lines))
    return {"clip": path.name, "acted": actions, "events": state.events}


async def main() -> None:
    load_keys(ROOT)
    results = await asyncio.gather(*(probe(Path(a)) for a in sys.argv[1:]))
    out = ROOT / "runs" / f"speech-{time.strftime('%m%d-%H%M%S')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")


asyncio.run(main())
