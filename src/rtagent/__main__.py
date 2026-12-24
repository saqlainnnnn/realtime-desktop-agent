"""Type instructions; the agent acts on your screen.

    ./win -m rtagent groq            # dry run: shows what it would do
    ./win -m rtagent groq --live     # really uses your mouse and keyboard
"""
import argparse
import asyncio
import sys

from .agent import KILL_KEY, ROOT, desktop_agent, save_log
from .cloud import load_keys, make_provider
from .infer import InferConfig

SHOWN = {"intent", "act", "dry_run", "outcome", "target_lost", "invalid_command", "call_error", "gave_up", "killed"}


def show(e: dict) -> None:
    if e["event"] in SHOWN:
        print("  ", e["event"], {k: v for k, v in e.items() if k not in {"t", "event"}}, flush=True)


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("provider", choices=["groq", "gemini"])
    p.add_argument("--live", action="store_true", help="really use the mouse and keyboard")
    p.add_argument("--calls-per-min", type=int, default=2, help="Groq's free limit counts about 2,400 tokens per call, 7,000 a minute")
    a = p.parse_args()
    load_keys(ROOT)
    provider = make_provider(a.provider)
    try:
        async with desktop_agent(provider, a.live, InferConfig(calls_per_min=a.calls_per_min), show) as state:
            print(f"{'LIVE' if a.live else 'Dry run'}. {KILL_KEY} stops the agent. "
                  "Your screen is sent to the model after each instruction. Empty line quits.")
            while not state.killed:
                line = await asyncio.to_thread(sys.stdin.readline)
                if not line.strip():
                    break
                state.set_instruction(line, final=True)
        print("log:", save_log(state, "agent"))
    finally:
        await provider.aclose()


asyncio.run(main())
