"""Type or speak instructions; the agent acts on your screen.

    ./win -m rtagent groq            # dry run: shows what it would do
    ./win -m rtagent groq --live     # really uses your mouse and keyboard
    ./win -m rtagent groq --voice    # listens to your microphone
"""
import argparse
import asyncio
import os
import sys

from .agent import KILL_KEY, ROOT, desktop_agent, save_log
from .cloud import load_keys, make_provider
from .infer import FREE_CALLS_PER_MIN, InferConfig
from .listen import listen
from .overlay import Captions, TargetFlash, WaitTimer
from .speech import microphone

SHOWN = {"intent", "cancelled", "incomplete", "act", "dry_run", "outcome", "target_lost", "invalid_command", "call_error", "gave_up", "killed"}


def show(e: dict) -> None:
    if e["event"] in SHOWN:
        print("  ", e["event"], {k: v for k, v in e.items() if k not in {"t", "event"}}, flush=True)


def shown_on(*windows):
    def on_event(e: dict) -> None:
        show(e)
        for w in windows:
            w.event(e)
    return on_event


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("provider", choices=["groq", "gemini"])
    p.add_argument("--live", action="store_true", help="really use the mouse and keyboard")
    p.add_argument("--voice", action="store_true", help="use the microphone; audio goes to Smallest")
    p.add_argument("--captions", action="store_true", help="show what it hears on the screen")
    p.add_argument("--calls-per-min", type=float, default=None, help="model rate limit (defaults to GROQ_CALLS_PER_MIN or free tier)")
    p.add_argument("--early-calls", action=argparse.BooleanOptionalAction, default=None,
                   help="start inference on partial speech (auto-enabled when calls-per-min >= 10)")
    p.add_argument("--uia", action=argparse.BooleanOptionalAction, default=True,
                   help="use Windows UI Automation with pixel fallback (default: on)")
    a = p.parse_args()
    load_keys(ROOT)
    default_rpm = float(os.environ.get(
        f"{a.provider.upper()}_CALLS_PER_MIN",
        30 if a.provider == "gemini" else FREE_CALLS_PER_MIN,
    ))
    calls_per_min = a.calls_per_min or default_rpm
    early_calls = (not a.voice or calls_per_min >= 10) if a.early_calls is None else a.early_calls
    provider = make_provider(a.provider)
    captions, flash, timer = (Captions() if a.captions else None), (TargetFlash() if a.captions else None), WaitTimer()
    try:
        async with desktop_agent(provider, a.live, InferConfig(calls_per_min=calls_per_min, early_calls=early_calls),
                                 shown_on(*filter(None, (timer, captions, flash))),
                                 captions and captions.rect, use_uia=a.uia) as state:
            print(f"{'LIVE' if a.live else 'Dry run'}. {KILL_KEY} stops the agent. "
                  "Your screen is sent to the model after each instruction. Empty line quits.")
            if a.voice:
                print('Listening. Say "stop" or "never mind" to cancel.')
                ears = asyncio.create_task(listen(state, microphone()))
                stopped = asyncio.create_task(state.signal.wait_for(lambda: state.killed))
                quit_ = asyncio.create_task(asyncio.to_thread(sys.stdin.readline))
                await asyncio.wait({ears, stopped, quit_}, return_when=asyncio.FIRST_COMPLETED)
                if ears.done() and ears.exception():
                    print("  stopped listening:", ears.exception())
                state.kill()
                ears.cancel()
                stopped.cancel()
                await asyncio.gather(ears, stopped, return_exceptions=True)
                if not quit_.done():
                    print("Press Enter to exit.")
            while not state.killed:
                line = await asyncio.to_thread(sys.stdin.readline)
                if not line.strip():
                    break
                state.set_instruction(line, final=True)
        print("log:", save_log(state, "agent"))
    finally:
        timer.close()
        if flash:
            flash.close()
        if captions:
            captions.close()
        await provider.aclose()


asyncio.run(main())
