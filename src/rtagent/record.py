"""Record the benchmark sentences with your microphone.

    ./win -m rtagent.record          # all five
    ./win -m rtagent.record 2        # redo number 2

Files stay on this computer, in runs/clips, until a test sends them to Smallest."""
import asyncio
import sys
import wave

from .agent import ROOT
from .speech import RATE, Endpointer, microphone

SENTENCES = {
    1: "Click the Archive button",
    2: "Set the name to Asha Rao, the email to asha at example dot com, the city to Pune, then click Save",
    3: "Click Start",
    4: "Click Continue",
    5: "Click Blue ... (short pause) ... no wait, click Green",
}


async def record(number: int) -> None:
    await asyncio.to_thread(input, f'\n{number}. Press Enter to start, then say:\n   "{SENTENCES[number]}"\n')
    # You end it yourself, so a pause in the middle never cuts a sentence off.
    stop = asyncio.create_task(asyncio.to_thread(input, "   RECORDING. Pause as long as you like. Press Enter when finished.\n"))
    chunks = []
    async for chunk in microphone():
        chunks.append(chunk)
        if stop.done():
            break
    del chunks[-10:]  # the sound of the Enter key
    ends = Endpointer()
    if not any([ends.feed(c) == "start" for c in chunks]):
        print("   heard no speech, nothing saved. Is the right microphone selected?")
        return
    path = ROOT / "runs" / "clips" / f"{number}.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(b"".join(chunks))
    print(f"   saved, {len(chunks) * 0.02:.1f} s")


async def main() -> None:
    for number in [int(a) for a in sys.argv[1:]] or SENTENCES:
        await record(number)


if __name__ == "__main__":
    asyncio.run(main())
