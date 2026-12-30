"""Voice demo on a full-screen test page. Uses your microphone and your mouse.

    ./win -m rtagent.demo popup         # say: "Click Continue" (popup appears while thinking)
    ./win -m rtagent.demo changed       # say: "Click Blue ... no wait, click Green"

Pages: static, form, moving, popup, changed, files. The model sees only the test page.
On-screen captions are enabled by default (--no-captions to hide). Audio beeps are off by default so speakers cannot trigger the microphone (--beep if using headphones).
Ctrl+Alt+Q ends the demo."""
import argparse
import asyncio
import os
import random

from .agent import KILL_KEY, ROOT, desktop_agent, save_log
from .cloud import load_keys, make_provider
from .infer import FREE_CALLS_PER_MIN, InferConfig
from .listen import listen
from .overlay import Captions, TargetFlash, WaitTimer, plain
from .speech import make_speech, microphone
from .testpage import kiosk

SAY = {
    "static": "Click the Archive button",
    "form": "Set the name to Asha, the city to Pune, then click Save",
    "moving": "Click Start",
    "popup": "Click Continue",
    "changed": "Click Blue ... no wait, click Green",
    "files": "Delete the file",
}


def make_popup_trigger(fire, delay_s: float = 0.08, schedule=None):
    """Return an event handler that triggers a popup once, right after the first model call starts."""
    armed = True

    def on_event(e: dict) -> None:
        nonlocal armed
        if armed and e["event"] == "call_start":
            armed = False
            if schedule is not None:
                schedule(delay_s, fire)
            else:
                asyncio.get_running_loop().call_later(delay_s, fire)
    return on_event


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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("page", choices=SAY)
    p.add_argument("--model", choices=["groq", "gemini"], default="groq")
    p.add_argument("--seconds", type=int, default=90, help="ends by itself after this long")
    p.add_argument("--captions", action=argparse.BooleanOptionalAction, default=True,
                   help="show what it hears on the screen (default: on)")
    p.add_argument("--beep", action=argparse.BooleanOptionalAction, default=False,
                   help="play audio cues (off by default so speakers do not trigger the mic)")
    p.add_argument("--calls-per-min", type=float, default=None,
                   help="model rate limit (defaults to GROQ_CALLS_PER_MIN or free-tier limit)")
    p.add_argument("--early-calls", action=argparse.BooleanOptionalAction, default=None,
                   help="start inference on partial speech (auto-enabled when calls-per-min >= 10)")
    p.add_argument("--uia", action=argparse.BooleanOptionalAction, default=True,
                   help="use Windows UI Automation with pixel fallback (default: on)")
    p.add_argument("--popup-delay", type=float, default=0.08,
                   help="seconds after first model call starts before showing the popup (popup page only)")
    return p


async def main() -> None:
    a = build_parser().parse_args()
    captions, flash, timer = None, None, WaitTimer()
    load_keys(ROOT)
    default_rpm = float(os.environ.get(
        f"{a.model.upper()}_CALLS_PER_MIN",
        30 if a.model == "gemini" else FREE_CALLS_PER_MIN,
    ))
    calls_per_min = a.calls_per_min or default_rpm
    early_calls = (calls_per_min >= 10) if a.early_calls is None else a.early_calls
    provider = make_provider(a.model)
    make_speech(lambda *_: None)  # fails here, before the page opens, if the key is missing

    popup_trigger = lambda _: None

    def on_event(e: dict) -> None:
        popup_trigger(e)
        timer.event(e)
        if captions:
            captions.event(e)
        if flash:
            flash.event(e)
        if text := plain(e):
            print("  ", text, flush=True)
        if not a.beep:
            return
        if e["event"] == "listening":
            beep(1)
        if e["event"] == "confirm":
            beep(2)
        if e["event"] == "waiting_for_quota":
            beep(1, 330, 500)

    cue = "Wait for the beep" if a.beep else 'Wait for "Listening"'
    print(f'{cue}, then say: "{SAY[a.page]}"\n{KILL_KEY} ends the demo.')
    try:
        async with kiosk(a.page, "demo", random.randrange(1, 10**6), ignore_taskbar=True) as (server, ready, covered, _):
            if a.page == "popup":
                popup_trigger = make_popup_trigger(lambda: server.popups.add("demo"), a.popup_delay)
            captions = Captions() if a.captions else None
            flash = TargetFlash() if a.captions else None
            cfg = InferConfig(calls_per_min=calls_per_min, early_calls=early_calls)
            async with desktop_agent(provider, live=True, cfg=cfg, on_event=on_event,
                                     hide=captions and captions.rect, use_uia=a.uia) as state:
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
            if flash:
                flash.close()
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
