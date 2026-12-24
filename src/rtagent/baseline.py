"""The traditional way, for comparison: wait for the whole instruction, take one
screenshot, wait for the whole reply, then run every command in it.

Same model, prompt, numbered screenshot and mouse as the agent. No streaming, no check
that the screen is still the same."""
from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable

from .commands import Command, Frame, InvalidCommand, JsonlBuffer, parse_command
from .execute import Executor, InputBackend
from .infer import RateLimiter
from .marks import annotate
from .provider import InferRequest, ModelProvider, Stage, Usage
from .state import AgentState


async def refuse(_: Command) -> bool:
    return False


async def run_baseline(state: AgentState, provider: ModelProvider, backend: InputBackend,
                       capture: Callable[[], Awaitable[Frame]], instruction: str,
                       limiter: RateLimiter) -> None:
    """The state is used for its log, the kill key and the covered-window check."""
    s, call_id = state, 1
    s.set_instruction(instruction, True)
    if s.killed:
        return
    waited = await limiter.acquire()
    if not s.check_screen():
        return
    began = time.perf_counter()
    frame = await capture()
    s.log("stage", call_id=call_id, name="capture", seconds=time.perf_counter() - began)
    view = marks = None
    if provider.numbered:
        began = time.perf_counter()
        view, marks = await asyncio.to_thread(annotate, frame.image)
        s.log("stage", call_id=call_id, name="marks", seconds=time.perf_counter() - began)
    s.log("call_start", call_id=call_id, frame_id=frame.id, version=s.intent_version,
          model=provider.name, mocked=provider.mocked, quota_wait_s=waited)
    buffer, lines, first = JsonlBuffer(), [], True
    try:
        async for item in provider.stream(InferRequest(call_id, frame, instruction, True, view=view)):
            if isinstance(item, Usage):
                s.log("usage", call_id=call_id, **vars(item))
            elif isinstance(item, Stage):
                s.log("stage", call_id=call_id, name=item.name, seconds=item.seconds)
            else:
                if first:
                    first = False
                    s.log("first_token", call_id=call_id)
                lines += buffer.feed(item)
    except Exception as e:
        s.log("call_error", call_id=call_id, error=repr(e), attempt=1)
        if wait := float(getattr(e, "retry_after", None) or 0):
            limiter.refused(wait)
        return
    lines += buffer.close()
    s.log("call_end", call_id=call_id)

    hands = Executor(s, backend, capture, refuse, dry_run=False)
    for line in lines:
        try:
            c = parse_command(line, frame, s.intent_version, call_id, marks)
        except InvalidCommand as e:
            s.log("invalid_command", call_id=call_id, line=line, error=str(e))
            continue
        if c.action == "done":
            break
        if not s.check_screen():
            return
        if c.destructive:
            s.log("outcome", outcome="denied", action=c.action, label=c.label)
            break
        s.log("act", action=c.action, label=c.label or c.key, x=c.x, y=c.y, moved=False)
        await hands.perform(c)
