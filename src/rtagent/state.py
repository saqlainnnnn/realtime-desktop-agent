"""State shared by the four loops. Mutate it only on the event loop thread."""
from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Callable

from .commands import Command, Frame


class Signal:
    """Broadcast wake-up: wait_for() re-checks its predicate on each notify()."""

    def __init__(self) -> None:
        self._event = asyncio.Event()

    def notify(self) -> None:
        event, self._event = self._event, asyncio.Event()
        event.set()

    async def wait_for(self, predicate: Callable[[], bool]) -> None:
        while not predicate():
            await self._event.wait()


class AgentState:
    def __init__(self, on_event: Callable[[dict], None] | None = None) -> None:
        self.signal = Signal()
        self.events: list[dict] = []
        self._on_event = on_event
        # observe: a single slot. A new frame replaces the old one, never queues.
        self.frame: Frame | None = None
        self.frame_seq = 0
        self.frames_replaced = 0
        self._frame_used = True
        # listen
        self.instruction = ""
        self.intent_version = 0
        self.intent_final = False
        self.speaking = False  # hold clicks: the words may be about to change
        # infer -> execute
        self.queue: deque[Command] = deque()
        self.executing = False
        self.dead_calls: set[int] = set()
        self.reinfer = False
        self.finished_version = 0  # the intent version that needs no more work
        self.lost_targets = 0  # in a row, for the current instruction
        self.lost_label = ""  # what the model just aimed at, if it was covered or changed
        self.last_done: tuple | None = None  # (intent version, action, label, text)
        self.last_action_ts = float("-inf")
        # Set by the test pages: what is covering the page, or "" if nothing is.
        self.covered_by: Callable[[], str] = lambda: ""
        self.history: list[str] = []
        self.killed = False

    def log(self, kind: str, **data) -> None:
        event = {"t": time.perf_counter(), "event": kind, **data}
        self.events.append(event)
        if self._on_event:
            self._on_event(event)

    def put_frame(self, frame: Frame) -> None:
        """Publish a frame that differs meaningfully from the previous one."""
        if not self._frame_used:
            self.frames_replaced += 1
        self.frame, self._frame_used = frame, False
        self.frame_seq += 1
        self.signal.notify()

    def take_frame(self) -> Frame:
        assert self.frame is not None
        self._frame_used = True
        return self.frame

    def set_instruction(self, text: str, final: bool, continues: bool = False) -> None:
        """Apply a transcript. Only changed words bump the version, so finalising
        an unchanged partial keeps the work already started on it. With continues,
        the user is adding to their last request, so what was done still counts."""
        text = " ".join(text.split())
        if words(text) != words(self.instruction) or (self.intent_final and final):
            self.intent_version += 1
            self._flush("intent changed")
            if not continues:
                self.history.clear()
            self.lost_targets, self.lost_label = 0, ""
            self.last_done = None
            self.reinfer = False
            self.intent_final = final
        else:
            self.intent_final = self.intent_final or final
        self.instruction = text
        self.log("intent", version=self.intent_version, text=text, final=final)
        self.signal.notify()

    def cancel(self, reason: str) -> None:
        """Forget the current instruction, without asking the model."""
        self.intent_version += 1
        self._flush(reason)
        self.history.clear()
        self.instruction, self.intent_final, self.reinfer = "", False, False
        self.log("cancelled", reason=reason)
        self.signal.notify()

    def invalidate_call(self, call_id: int, reason: str) -> None:
        """Drop everything left from one model call and look at the screen again."""
        self.dead_calls.add(call_id)
        self._flush(reason)
        self.reinfer = True
        self.signal.notify()

    def finish(self, version: int) -> None:
        self.finished_version = version
        self._flush("finished")
        self.signal.notify()

    def check_screen(self) -> bool:
        """Before sending or clicking anything. Stops the agent if the page is covered."""
        if not self.killed and (window := self.covered_by()):
            self.log("wrong_screen", covered_by=window)
            self.kill()
        return not self.killed

    def kill(self) -> None:
        """Latches. From another thread: loop.call_soon_threadsafe(state.kill)."""
        if not self.killed:
            self.log("killed")
        self.killed = True
        self._flush("killed")
        self.signal.notify()

    def _flush(self, reason: str) -> None:
        if self.queue:
            self.log("flushed", count=len(self.queue), reason=reason)
            self.queue.clear()


def words(text: str) -> list[str]:
    # Speech engines often add punctuation and capitals only when finalising.
    return [w for w in (t.strip(".,!?;:").casefold() for t in text.split()) if w]
