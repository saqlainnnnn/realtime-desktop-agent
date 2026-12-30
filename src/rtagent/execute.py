"""Execute loop: validate, check staleness, run, log."""
from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Protocol

from .commands import Command, Frame
from .staleness import StalenessConfig, check_target
from .state import AgentState


def describe(c: Command) -> str:
    """How the model is told about an action already done."""
    if c.action == "type":
        return f"typed {c.text!r} into {c.label or 'a field'}"
    return f"{c.action} {c.label or c.key}".strip()


class InputBackend(Protocol):
    """Calls are synchronous and short: nothing may run between check and act."""

    def move(self, x: int, y: int) -> None: ...
    def click(self, x: int, y: int, count: int) -> None: ...
    def scroll(self, dy: int) -> None: ...
    def type_text(self, text: str) -> None: ...
    def key(self, key: str) -> None: ...


class Executor:
    MAX_LOST_TARGETS = 3  # then give up, instead of spending quota on a moving picture
    TYPE_CHUNK = 8  # characters typed between checks for a kill or new intent

    def __init__(
        self, state: AgentState, backend: InputBackend,
        capture: Callable[[], Awaitable[Frame]],
        confirm: Callable[[Command], Awaitable[bool]],
        dry_run: bool = True, staleness: StalenessConfig = StalenessConfig(),
        focus_settle_s: float = 0.025,
    ) -> None:
        self.state, self.backend, self.capture, self.confirm = state, backend, capture, confirm
        self.dry_run, self.staleness, self.focus_settle_s = dry_run, staleness, focus_settle_s

    async def run(self) -> None:
        s = self.state
        while True:
            await s.signal.wait_for(lambda: s.killed or bool(s.queue))
            if s.killed:
                return
            command = s.queue.popleft()
            s.executing = True
            try:
                outcome = await self._process(command)
            except Exception as e:
                outcome = "error"
                s.log("execute_error", error=repr(e))
                # Input may be half done and retrying could repeat it, so stop.
                if s.intent_version == command.intent_version:
                    s.finish(command.intent_version)
            finally:
                s.executing = False
                s.signal.notify()
            s.log("outcome", outcome=outcome, action=command.action, label=command.label,
                  call_id=command.call_id, frame_id=command.frame.id,
                  version=command.intent_version)

    def _obsolete(self, c: Command) -> str:
        s = self.state
        if s.killed:
            return "killed"
        if c.intent_version != s.intent_version:
            return "stale_intent"
        return "invalidated" if c.call_id in s.dead_calls else ""

    async def _process(self, c: Command) -> str:
        s = self.state
        if why := self._obsolete(c):
            return why
        if not c.reversible and (s.speaking or not s.intent_final):
            await s.signal.wait_for(
                lambda: bool(self._obsolete(c)) or (s.intent_final and not s.speaking))
            if why := self._obsolete(c):
                return why
        if c.action == "done":
            if not s.history and s.last_done is None:
                s.log("done_nothing")
            s.finish(c.intent_version)
            return "done"
        if c.destructive and not self.dry_run:
            s.log("confirm", action=c.action, label=c.label or c.key)
            approved = await self._confirmed(c)
            if why := self._obsolete(c):
                return why
            if not approved:
                s.finish(c.intent_version)  # do not re-infer and ask again
                return "denied"

        # Last, because waiting for speech or a confirmation ages the frame.
        moved = False
        if c.x is not None and c.y is not None:
            current = await self.capture()
            check = await asyncio.to_thread(
                check_target, c.frame.image, current.image, c.x, c.y, self.staleness)
            if why := self._obsolete(c):
                return why
            if check.status == "lost":
                s.log("target_lost", call_id=c.call_id, reason=check.reason)
                s.put_frame(current)
                s.lost_targets += 1
                s.lost_label = c.label or "that"
                if s.lost_targets >= self.MAX_LOST_TARGETS:
                    s.log("gave_up", reason="the target keeps changing", label=c.label)
                    s.finish(c.intent_version)
                    return "gave_up"
                s.invalidate_call(c.call_id, "target lost")
                return "stale_target"
            moved = check.status == "moved"
            c = replace(c, x=check.x, y=check.y)

        if not s.check_screen():
            return "killed"
        # No await between the last _obsolete() check and the input below.
        if self.dry_run:
            s.log("dry_run", action=c.action, x=c.x, y=c.y, text=c.text, key=c.key)
            return "dry_run"
        s.lost_targets, s.lost_label = 0, ""
        s.log("act", action=c.action, label=c.label or c.key, x=c.x, y=c.y, moved=moved)
        complete = await self.perform(c)
        s.last_action_ts = time.perf_counter()
        if not self._obsolete(c):
            if not c.reversible:
                s.last_done = (c.intent_version, c.action, c.label, c.text)
            s.history.append(describe(c))
        return ("relocated" if moved else "ok") if complete else "interrupted"

    async def perform(self, c: Command) -> bool:
        b = self.backend
        if c.action == "move":
            b.move(c.x, c.y)
        elif c.action in {"click", "double_click"}:
            b.click(c.x, c.y, 2 if c.action == "double_click" else 1)
        elif c.action == "scroll":
            if c.x is not None:
                b.move(c.x, c.y)
            b.scroll(c.dy)
        elif c.action == "key":
            b.key(c.key)
        elif c.action == "type":
            if c.x is not None:
                b.click(c.x, c.y, 1)
                if self.focus_settle_s > 0:
                    await asyncio.sleep(self.focus_settle_s)
            for i in range(0, len(c.text), self.TYPE_CHUNK):
                if self._obsolete(c):
                    return False
                b.type_text(c.text[i:i + self.TYPE_CHUNK])
                await asyncio.sleep(0)
        return True

    async def _confirmed(self, c: Command) -> bool:
        """Ask the user, but stop asking if the command becomes obsolete."""
        answer = asyncio.ensure_future(self.confirm(c))
        obsolete = asyncio.create_task(
            self.state.signal.wait_for(lambda: bool(self._obsolete(c))))
        try:
            await asyncio.wait({answer, obsolete}, return_when=asyncio.FIRST_COMPLETED)
            return answer.done() and answer.result() is True
        finally:
            answer.cancel()
            obsolete.cancel()
            await asyncio.gather(answer, obsolete, return_exceptions=True)
