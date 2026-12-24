"""The traditional way, for comparison: wait for the whole instruction, take one
screenshot, wait for the whole reply, then run every command in it.

Same model, prompt, numbered screenshot and mouse as the agent. No streaming, no check
that the screen is still the same. With one_action it instead takes a new screenshot
after every action, like many computer-use agents."""
from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable

from .commands import Command, Frame, InvalidCommand, JsonlBuffer, parse_command
from .execute import Executor, InputBackend, describe
from .infer import RateLimiter
from .marks import annotate
from .provider import InferRequest, ModelProvider, Stage, Usage
from .state import AgentState


MAX_STEPS = 8  # one_action only
MAX_RETRIES = 3
GIVE_UP_WAIT_S = 60  # longer means the daily limit is used up
SETTLE_S = 0.1  # the same pause the agent takes after its own action


async def refuse(_: Command) -> bool:
    return False


async def run_baseline(state: AgentState, provider: ModelProvider, backend: InputBackend,
                       capture: Callable[[], Awaitable[Frame]], instruction: str,
                       limiter: RateLimiter, one_action: bool = False) -> None:
    """The state is used for its log, the kill key and the covered-window check."""
    state.set_instruction(instruction, True)
    hands = Executor(state, backend, capture, refuse, dry_run=False)
    history: list[str] = []
    for _ in range(MAX_STEPS if one_action else 1):
        commands = await _ask(state, provider, capture, instruction, limiter, tuple(history))
        for c in commands[:1] if one_action else commands:
            if c.action == "done" or not state.check_screen():
                return
            if c.destructive:
                state.log("outcome", outcome="denied", action=c.action, label=c.label)
                return
            state.log("act", action=c.action, label=c.label or c.key, x=c.x, y=c.y, moved=False)
            await hands.perform(c)
            history.append(describe(c))
        if not commands:
            return
        if one_action:
            await asyncio.sleep(SETTLE_S)


async def _ask(s: AgentState, provider: ModelProvider, capture: Callable[[], Awaitable[Frame]],
               instruction: str, limiter: RateLimiter, history: tuple[str, ...],
               attempt: int = 1) -> list[Command]:
    """One screenshot, one complete reply."""
    if s.killed:
        return []
    if (delay := limiter.delay()) > 0.05:
        s.log("waiting_for_quota", seconds=round(delay, 1))
    waited = await limiter.acquire()
    if not s.check_screen():
        return []
    call_id = 1 + sum(e["event"] == "call_start" for e in s.events)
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
        async for item in provider.stream(InferRequest(call_id, frame, instruction, True, history, view)):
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
        s.log("call_error", call_id=call_id, error=repr(e),
              retry_after=float(getattr(e, "retry_after", None) or 0), attempt=attempt)
        wait = float(getattr(e, "retry_after", None) or 0)
        if not wait or attempt > MAX_RETRIES or wait > GIVE_UP_WAIT_S:
            return []
        # The same patience as the agent, or the free tier would decide who wins.
        limiter.refused(wait)
        return await _ask(s, provider, capture, instruction, limiter, history, attempt + 1)
    lines += buffer.close()
    s.log("call_end", call_id=call_id)
    commands = []
    for line in lines:
        try:
            commands.append(parse_command(line, frame, s.intent_version, call_id, marks))
        except InvalidCommand as e:
            s.log("invalid_command", call_id=call_id, line=line, error=str(e))
    return commands
