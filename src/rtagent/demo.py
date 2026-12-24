"""Voice demo on a full-screen test page. Uses your microphone and your mouse.

    ./win -m rtagent.demo changed       # say: "Click Blue ... no wait, click Green"

Pages: static, form, moving, changed, files. The model sees only the test page.
One beep: speak now. One long low beep: waiting for the free tier's limit. Two beeps: it wants to do something risky, F8 = yes, F9 = no.
Ctrl+Alt+Q ends the demo."""
import argparse
import asyncio
import random

from .agent import KILL_KEY, ROOT, desktop_agent, save_log
from .cloud import load_keys, make_provider
from .infer import FREE_CALLS_PER_MIN, InferConfig
from .listen import listen
from .overlay import Captions, WaitTimer, plain
from .speech import make_speech, microphone
from .testpage import kiosk

SAY = {
    "static": "Click the Archive button",
    "form": "Set the name to Asha, the city to Pune, then click Save",
    "moving": "Click Start",
    "changed": "Click Blue ... no wait, click Green",
    "files": "Delete the file",
}
def beep(times: int, pitch: int = 880, ms: int = 120) -> None:
    import winsound

    def sound() -> None:
        for _ in range(times):
            winsound.Beep(pitch, ms)
    asyncio.get_running_loop().run_in_executor(None, sound)  # Beep blocks


def report(events: list[dict]) -> None:
    """Time from the end of speech to each click or keystroke."""
    stopped = None
    for e in events:
        if e["event"] == "speech_end":
            stopped = e["stopped_at"]
        elif e["event"] == "act" and stopped and e["action"] not in {"move", "scroll"}:
            print(f"  end of speech to {e['action']}: {(e['t'] - stopped) * 1000:.0f} ms")


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("page", choices=SAY)
    p.add_argument("--model", choices=["groq", "gemini"], default="groq")
    p.add_argument("--seconds", type=int, default=90, help="ends by itself after this long")
    p.add_argument("--captions", action="store_true", help="show what it hears on the screen")
    a = p.parse_args()
    captions, timer = None, WaitTimer()
    load_keys(ROOT)
    provider = make_provider(a.model)
    make_speech(lambda *_: None)  # fails here, before the page opens, if the key is missing

    def on_event(e: dict) -> None:
        timer.event(e)
        if captions:
            captions.event(e)
        if text := plain(e):
            print("  ", text, flush=True)
        if e["event"] == "listening":
            beep(1)
        if e["event"] == "confirm":
            beep(2)
        if e["event"] == "waiting_for_quota":
            beep(1, 330, 500)

    print(f'Wait for the beep, then say: "{SAY[a.page]}"\n{KILL_KEY} ends the demo.')
    try:
        async with kiosk(a.page, "demo", random.randrange(1, 10**6)) as (server, ready, covered, _):
            captions = Captions() if a.captions else None
            cfg = InferConfig(calls_per_min=FREE_CALLS_PER_MIN, early_calls=False)
            async with desktop_agent(provider, live=True, cfg=cfg, on_event=on_event, hide=captions and captions.rect) as state:
                state.covered_by = covered
                state.log("page", rects=ready["rects"], dpr=ready["dpr"])
                ears = asyncio.create_task(listen(state, microphone()))
                ended = asyncio.create_task(state.signal.wait_for(lambda: state.killed))
                await asyncio.wait({ears, ended}, timeout=a.seconds, return_when=asyncio.FIRST_COMPLETED)
                if ears.done() and not ears.cancelled() and ears.exception():
                    print("  stopped listening:", ears.exception())
                state.kill()
                for t in (ears, ended):
                    t.cancel()
                await asyncio.gather(ears, ended, return_exceptions=True)
                clicks = [c["target"] for c in server.of("demo", "click")]
                state.log("page_saw", clicks=clicks)
            if captions:
                captions.close()
        print("page saw clicks on:", clicks)
        if clicks:
            report(state.events)
        else:
            print("  the page was never clicked, so there is no valid time to report")
        print("log:", save_log(state, f"demo-{a.page}"))
    finally:
        timer.close()
        await provider.aclose()


if __name__ == "__main__":
    asyncio.run(main())
