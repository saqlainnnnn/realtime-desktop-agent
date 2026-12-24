"""Checks the Windows parts. Sends nothing anywhere unless given a real model,
which then sees only the full-screen test page.

    ./win -m rtagent.smoke           # no windows, no mouse: capture, dry run, hotkeys
    ./win -m rtagent.smoke --live    # opens the test page full screen and clicks one button
    ./win -m rtagent.smoke --live groq --runs 3    # the same with the real model
"""
import argparse
import asyncio
import ctypes
import json
import subprocess
import tempfile
import time

from .agent import ROOT, desktop_agent, save_log
from .cloud import load_keys, make_provider
from .infer import InferConfig
from .pageserver import PageServer
from .provider import MockProvider

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
FAST = InferConfig(calls_per_min=1000)


def click_then_done(x, y, label):
    return MockProvider(lambda r: [json.dumps({"action": "click", "x": x, "y": y, "label": label}),
                                   json.dumps({"action": "done"})], first_token_s=0.2)


async def until(pred, timeout=10):
    async with asyncio.timeout(timeout):
        while not pred():
            await asyncio.sleep(0.01)


def finished(state):
    return any(e["event"] == "outcome" and e["outcome"] == "done" for e in state.events)


def still_spot(images):
    """A place that has not changed lately: the agent rightly refuses moving targets."""
    h, w = images[0].shape[:2]
    spots = [(x, y) for y in range(100, h - 99, 80) for x in range(100, w - 99, 80)]
    def change(spot):
        x, y = spot
        cut = [i[y - 40:y + 40, x - 40:x + 40].astype(int) for i in images]
        return max(abs(a - cut[-1]).max() for a in cut)
    return min(spots, key=change)


async def quiet():
    model = MockProvider(lambda r: [], first_token_s=0.2)
    async with desktop_agent(model, live=False, cfg=FAST) as state:
        await until(lambda: state.frame)
        print("capture:", state.frame.image.shape)
        seen = []
        for _ in range(6):
            seen.append(state.frame.image)
            await asyncio.sleep(0.5)
        print(f"idle 3 s: {len(model.requests)} model calls, {state.frame_seq} meaningful changes")
        model.script = click_then_done(*still_spot(seen + [state.frame.image]), "a still spot").script
        state.set_instruction("click a still spot", True)
        try:
            await until(lambda: finished(state), 5)
        except TimeoutError:
            raise SystemExit(f"FAIL, log: {save_log(state, 'smoke')}")
        print("dry run:", [e["outcome"] for e in state.events if e["event"] == "outcome"])
        # Deliver the hotkey message directly: tests everything after the key press.
        import threading
        tid = next(t.native_id for t in threading.enumerate() if t.name == "hotkeys")
        ctypes.windll.user32.PostThreadMessageW(tid, 0x0312, 0, 0)
        await until(lambda: state.killed)
        print("kill hotkey: registered, and stops the agent")


def shows_button(image, x, y):
    """The button's own blue, just inside its left edge, where there is no text."""
    b, g, r = (int(v) for v in image[y + 23, x + 8])
    return abs(b - 0xA8) < 12 and abs(g - 0x5F) < 12 and abs(r - 0x2F) < 12


async def live_run(run: int, provider) -> bool:
    server, name = PageServer(), f"smoke{run}"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        chrome = subprocess.Popen([CHROME, "--kiosk", "--no-first-run", "--no-default-browser-check",
                                   f"--user-data-dir={profile}", server.page("static", name, 6 + run)])
        try:
            await until(lambda: server.of(name, "ready"), 20)
            ready = server.of(name, "ready")[-1]
            x, y, w, h = (round(v * ready["dpr"]) for v in ready["rects"]["Archive"])
            model = provider or click_then_done(x + w // 2, y + h // 2, "Archive")
            cfg = InferConfig(calls_per_min=2) if provider else FAST
            async with desktop_agent(model, live=True, cfg=cfg) as state:
                began = time.perf_counter()
                try:
                    # The page reports ready before Windows has finished showing it.
                    await until(lambda: state.frame and shows_button(state.frame.image, x, y))
                    began = time.perf_counter()
                    state.set_instruction("Click the Archive button", True)
                    await until(lambda: state.killed or state.finished_version == state.intent_version)
                    await asyncio.sleep(0.3)
                except TimeoutError:
                    print("timed out; button visible on screen:",
                          bool(state.frame and shows_button(state.frame.image, x, y)))
                clicks = server.of(name, "click")
                state.log("page_saw", clicks=[{k: c[k] for k in ("target", "x", "y", "t")} for c in clicks])
                passed = [c["target"] for c in clicks] == ["Archive"]
                print(f"run {run}:", "PASS" if passed else "FAIL",
                      "| agent did", [e["outcome"] for e in state.events if e["event"] == "outcome"],
                      "| page saw", [c["target"] for c in clicks])
                if clicks:
                    print(f"  instruction to click: {(clicks[0]['t'] - began) * 1000:.0f} ms, "
                          f"{model.name}{' (MOCK, 200 ms fake delay)' if model.mocked else ''}")
                print("  log:", save_log(state, f"smoke-{run}"), flush=True)
                return passed
        finally:
            chrome.terminate()
            chrome.wait(5)
            server.close()


async def live(kind: str, runs: int) -> None:
    load_keys(ROOT)
    provider = None if kind == "mock" else make_provider(kind)
    try:
        passed = 0
        for run in range(1, runs + 1):
            began = time.perf_counter()
            passed += await live_run(run, provider)
            if provider and run < runs:  # stay under the free tier's tokens per minute
                await asyncio.sleep(max(0, 31 - (time.perf_counter() - began)))
        print(f"{passed}/{runs} passed")
    finally:
        if provider:
            await provider.aclose()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--live", choices=["mock", "groq", "gemini"], nargs="?", const="mock")
    p.add_argument("--runs", type=int, default=1)
    a = p.parse_args()
    asyncio.run(live(a.live, a.runs) if a.live else quiet())
