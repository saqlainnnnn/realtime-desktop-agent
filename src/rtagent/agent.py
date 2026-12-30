"""Wires the loops together on the live Windows desktop."""
from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

from .commands import Command
from .execute import Executor
from .infer import InferConfig, InferLoop, RateLimiter
from .observe import Observer
from .provider import ModelProvider
from .staleness import warm_up
from .state import AgentState
from .uia import UiaFinder

ROOT = Path(__file__).resolve().parents[2]
KILL_KEY = "ctrl+alt+q"


class Approval:
    """Waits for F8 or F9. No answer means nothing happens."""

    def __init__(self) -> None:
        self._pending: asyncio.Future[bool] | None = None

    def answer(self, approved: bool) -> None:
        if self._pending and not self._pending.done():
            self._pending.set_result(approved)

    async def __call__(self, c: Command) -> bool:
        print(f"\n  CONFIRM {c.action} {c.label or c.key!r}?  F8 = yes, F9 = no", flush=True)
        self._pending = asyncio.get_running_loop().create_future()
        try:
            return await self._pending
        finally:
            self._pending = None


@asynccontextmanager
async def desktop(provider: ModelProvider, on_event=None, hide=None):
    """The screen, the kill key and a warm connection, with nothing acting yet.
    Yields the state, the screen, the approval keys and start(loop)."""
    from .win import Hotkeys, Screen, make_dpi_aware
    make_dpi_aware()
    state, approval = AgentState(on_event), Approval()
    loop = asyncio.get_running_loop()
    on_loop = lambda fn, *a: lambda: loop.call_soon_threadsafe(fn, *a)
    # Raises if a key is taken, so the agent never acts without a working kill key.
    hotkeys = Hotkeys({KILL_KEY: on_loop(state.kill), "f8": on_loop(approval.answer, True),
                       "f9": on_loop(approval.answer, False)})
    screen, tasks = None, []
    try:
        began = time.perf_counter()
        await asyncio.gather(provider.warm(), asyncio.to_thread(warm_up))
        state.log("warmed", seconds=time.perf_counter() - began)
        screen = Screen(hide)

        def start(part) -> None:
            task = asyncio.create_task(part.run())
            # A dead loop must not leave the others acting without it.
            task.add_done_callback(lambda t: _loop_ended(state, t))
            tasks.append(task)
        yield state, screen, approval, start
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if screen:
            screen.close()
        hotkeys.close()


@asynccontextmanager
async def desktop_agent(provider: ModelProvider, live: bool = False, cfg: InferConfig = InferConfig(),
                        on_event=None, hide=None, limiter: RateLimiter | None = None,
                        use_uia: bool = True):
    """Run the agent; set instructions on the yielded state. Dry-run unless live."""
    from .win import WindowsInput
    uia = UiaFinder() if use_uia else None
    try:
        async with desktop(provider, on_event, hide) as (state, screen, approval, start):
            start(Observer(state, screen.capture))
            start(InferLoop(state, provider, cfg, limiter, detect_boxes=uia.find if uia else None))
            start(Executor(state, WindowsInput(), screen.capture, approval, dry_run=not live))
            yield state
    finally:
        if uia:
            uia.close()


def _loop_ended(state: AgentState, task: asyncio.Task) -> None:
    if not task.cancelled() and task.exception():
        state.log("loop_crashed", error=repr(task.exception()))
        print(f"  agent stopped: {task.exception()!r}", flush=True)
        state.kill()


def save_log(state: AgentState, name: str) -> Path:
    """Written at the end, so slow disk writes never add latency."""
    path = ROOT / "runs" / f"{name}-{time.strftime('%m%d-%H%M%S')}.jsonl"
    path.parent.mkdir(exist_ok=True)
    path.write_text("".join(json.dumps(e) + "\n" for e in state.events), encoding="utf-8")
    return path
