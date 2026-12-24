"""Infer loop: wake on change, stream commands, cancel when the intent moves on."""
from __future__ import annotations

import asyncio
import time
from contextlib import aclosing
from dataclasses import dataclass

from .commands import InvalidCommand, JsonlBuffer, parse_command
from .marks import Mark, annotate
from .provider import InferRequest, ModelProvider, Stage, Usage
from .state import AgentState


NOTHING_DONE = ("You replied done, but nothing has been done yet. If a popup covers the target, "
                "close it. If the instruction makes no sense for this screen, reply done again.")
TARGET_LOST = ('You chose "{}", but it was covered or changed before it could be used, so nothing '
               "was done. If a popup is open now, click the button that closes it.")
# What Groq's free tier really allows: 7,000 input tokens a minute, and its own counter
# goes up by about 3,200 per call, well above the usage it reports.
FREE_CALLS_PER_MIN = 2.2


@dataclass(frozen=True)
class InferConfig:
    calls_per_min: float = 10
    partial_debounce_s: float = 0.15  # each partial would otherwise cost a call
    settle_s: float = 0.1  # let the UI react to our last action first
    early_calls: bool = True  # call on partial speech; costs quota on every pause
    max_retries: int = 3
    retry_base_s: float = 1.0


class RateLimiter:
    """Allows `per_window` calls at once, then refills steadily, the way providers
    count tokens per minute. Cancelled calls still count."""

    def __init__(self, per_window: float, window_s: float = 60.0) -> None:
        self.per_window, self._rate = per_window, per_window / window_s
        self._level, self._at = per_window, time.perf_counter()
        self.started = 0

    def delay(self, calls: float = 1) -> float:
        """Seconds until this many calls could start at once."""
        now = time.perf_counter()
        self._level = min(self.per_window, self._level + (now - self._at) * self._rate)
        self._at = now
        return max(0.0, (min(calls, self.per_window) - self._level) / self._rate)

    async def acquire(self) -> float:
        began = time.perf_counter()
        while (wait := self.delay()) > 1e-4:
            await asyncio.sleep(wait)
        self._level -= 1
        self.started += 1
        return time.perf_counter() - began

    def refused(self, retry_after: float) -> None:
        """The provider's own count wins over our estimate: next call in `retry_after`."""
        self.delay()
        self._level = 1 - retry_after * self._rate


class InferLoop:
    def __init__(self, state: AgentState, provider: ModelProvider,
                 cfg: InferConfig = InferConfig(), limiter: RateLimiter | None = None) -> None:
        self.state, self.provider, self.cfg = state, provider, cfg
        self.limiter = limiter or RateLimiter(cfg.calls_per_min)
        self._call_id = 0
        self._seen_version = 0
        self._seen_frame = 0
        self._failures = 0
        self._emitted = 0  # commands from the current call
        self._marks: dict[int, Mark] | None = None
        self._doubted_version = 0  # intent whose empty "done" we already questioned
        self._note = ""

    def _should_infer(self) -> bool:
        s = self.state
        if s.frame is None or not s.instruction or s.finished_version == s.intent_version:
            return False
        if not self.cfg.early_calls and (s.speaking or not s.intent_final):
            return False
        if s.intent_version != self._seen_version:
            return True
        # Same intent: let the actions already planned land before looking again.
        if s.queue or s.executing:
            return False
        if self._note and not s.intent_final:
            return False  # an odd reply to half a sentence is not worth another call
        return s.reinfer or s.frame_seq != self._seen_frame

    async def run(self) -> None:
        s = self.state
        while True:
            await s.signal.wait_for(lambda: s.killed or self._should_infer())
            if s.killed:
                return
            version = s.intent_version
            if version != self._seen_version:
                self._failures, self._note = 0, ""
            self._call_id += 1
            call_id = self._call_id
            call = asyncio.create_task(self._call(call_id, version))
            # Not cancelled by "done": usage arrives at the end of the stream, and
            # cutting it off would undercount tokens on every successful run.
            obsolete = asyncio.create_task(s.signal.wait_for(
                lambda: s.killed or s.intent_version != version or call_id in s.dead_calls))
            try:
                await asyncio.wait({call, obsolete}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                was_running = call.cancel()
                obsolete.cancel()
                await asyncio.gather(call, obsolete, return_exceptions=True)
            if was_running:
                s.log("call_cancelled", call_id=call_id)

    async def _call(self, call_id: int, version: int) -> None:
        s, cfg = self.state, self.cfg
        if not s.intent_final:
            # New words cancel this task, so sleeping here is the debounce.
            try:
                await asyncio.wait_for(
                    s.signal.wait_for(lambda: s.intent_final), cfg.partial_debounce_s)
            except TimeoutError:
                pass
        await asyncio.sleep(max(0.0, s.last_action_ts + cfg.settle_s - time.perf_counter()))
        # The same notify() can wake this task and the one that cancels it, so
        # check again rather than spend quota on a superseded instruction.
        if s.killed or s.intent_version != version:
            return
        if (delay := self.limiter.delay()) > 0.05:
            s.log("waiting_for_quota", seconds=round(delay, 1))
        waited = await self.limiter.acquire()
        if s.intent_version != version or not s.check_screen():
            return

        # Snapshot only now, so the waits above never age the frame.
        self._seen_version, self._seen_frame = version, s.frame_seq
        s.reinfer = False
        frame = s.take_frame()
        note, self._note, self._emitted, self._marks, view = self._note, "", 0, None, None
        if s.lost_label:
            note = TARGET_LOST.format(s.lost_label)
        if self.provider.numbered:
            began = time.perf_counter()
            view, self._marks = await asyncio.to_thread(annotate, frame.image)
            s.log("stage", call_id=call_id, name="marks", seconds=time.perf_counter() - began)
        request = InferRequest(call_id, frame, s.instruction, s.intent_final,
                               tuple(s.history), view, note)
        s.log("call_start", call_id=call_id, frame_id=frame.id, version=version,
              model=self.provider.name, mocked=self.provider.mocked, quota_wait_s=waited)
        buffer, first = JsonlBuffer(), True
        try:
            async with aclosing(self.provider.stream(request)) as stream:
                async for item in stream:
                    if isinstance(item, Usage):
                        s.log("usage", call_id=call_id, **vars(item))
                        continue
                    if isinstance(item, Stage):
                        s.log("stage", call_id=call_id, name=item.name, seconds=item.seconds)
                        continue
                    if first:
                        first = False
                        s.log("first_token", call_id=call_id)
                    for line in buffer.feed(item):
                        self._emit(line, request, version)
            for line in buffer.close():
                self._emit(line, request, version)
            s.log("call_end", call_id=call_id)
            self._failures = 0
        except Exception as e:
            self._failures += 1
            s.log("call_error", call_id=call_id, error=repr(e),
                  retry_after=float(getattr(e, "retry_after", None) or 0), attempt=self._failures)
            if self._failures <= cfg.max_retries:
                wait = float(getattr(e, "retry_after", None) or 0)
                if wait:
                    # Kept in the limiter too, so repeating the instruction waits no longer.
                    self.limiter.refused(wait)
                    s.log("waiting_for_quota", seconds=round(wait, 1))
                await asyncio.sleep(max(wait, cfg.retry_base_s * 2 ** (self._failures - 1)))
                s.reinfer = True

    def _emit(self, line: str, request: InferRequest, version: int) -> None:
        s = self.state
        # Text can still arrive between an invalidation and the cancel.
        if (s.killed or s.intent_version != version or s.finished_version == version
                or request.call_id in s.dead_calls):
            return
        try:
            command = parse_command(line, request.frame, version, request.call_id,
                                    self._marks)
        except InvalidCommand as e:
            s.log("invalid_command", call_id=request.call_id, line=line, error=str(e))
            return
        if (command.action == "done" and not self._emitted and not s.history
                and self._doubted_version != version):
            # "Done" before doing anything, e.g. because a popup hides the target.
            # Ask once more; a second time we believe it.
            self._doubted_version, self._note, s.reinfer = version, NOTHING_DONE, True
            s.log("done_doubted", call_id=request.call_id)
            return
        if (not self._emitted and command.action != "done"
                and s.last_done == (version, command.action, command.label, command.text)):
            # A new look at the screen, and it only wants to repeat what it just did.
            s.log("repeat_ignored", call_id=request.call_id, action=command.action, label=command.label)
            s.finish(version)
            return
        self._emitted += 1
        s.log("command", call_id=request.call_id, action=command.action)
        s.queue.append(command)
        s.signal.notify()
