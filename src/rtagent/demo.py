"""Voice demo on a full-screen test page. Uses your microphone and your mouse.

    ./win -m rtagent.demo changed       # say: "Click Blue ... no wait, click Green"

Pages: static, form, moving, changed, files. The model sees only the test page.
One beep: speak now. Two beeps: it wants to do something risky, F8 = yes, F9 = no.
Ctrl+Alt+Q ends the demo."""
import argparse
import asyncio
import random

from .agent import KILL_KEY, ROOT, desktop_agent, save_log
from .cloud import load_keys, make_provider
from .infer import InferConfig
from .listen import listen
from .speech import make_speech, microphone
from .testpage import kiosk

SAY = {
    "static": "Click the Archive button",
    "form": "Set the name to Asha, the city to Pune, then click Save",
    "moving": "Click Start",
    "changed": "Click Blue ... no wait, click Green",
    "files": "Delete the file",
}
SHOWN = {"intent", "cancelled", "incomplete", "act", "outcome", "gave_up", "invalid_command", "call_error", "killed"}


def beep(times: int) -> None:
    import winsound

    def sound() -> None:
        for _ in range(times):
            winsound.Beep(880, 120)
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
    a = p.parse_args()
    load_keys(ROOT)
    provider = make_provider(a.model)
    make_speech(lambda *_: None)  # fails here, before the page opens, if the key is missing

    def on_event(e: dict) -> None:
        if e["event"] in SHOWN:
            print("  ", e["event"], {k: v for k, v in e.items()
                                     if k in {"text", "final", "action", "label", "outcome", "reason", "error"}}, flush=True)
        if e["event"] == "listening":
            beep(1)
        if e["event"] == "confirm":
            beep(2)

    print(f'Wait for the beep, then say: "{SAY[a.page]}"\n{KILL_KEY} ends the demo.')
    try:
        async with kiosk(a.page, "demo", random.randrange(1, 10**6)) as (server, _):
            await asyncio.sleep(1)
            cfg = InferConfig(calls_per_min=2, early_calls=False)
            async with desktop_agent(provider, live=True, cfg=cfg, on_event=on_event) as state:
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
        print("page saw clicks on:", clicks)
        report(state.events)
        print("log:", save_log(state, f"demo-{a.page}"))
    finally:
        await provider.aclose()


if __name__ == "__main__":
    asyncio.run(main())
