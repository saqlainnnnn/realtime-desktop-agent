"""Infer loop: wake on change, stream commands, cancel when the intent moves on."""
from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from contextlib import aclosing
from dataclasses import dataclass

import numpy as np

from .commands import Frame, InvalidCommand, JsonlBuffer, parse_command
from .marks import Box, Mark, annotate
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
    barge_in_cancel_s: float = 0.25  # sustained speech cancels an in-flight final call
    max_retries: int = 3
    retry_base_s: float = 1.0


@dataclass(frozen=True)
class _Prepared:
    frame_id: int
    view: np.ndarray | None
    marks: dict[int, Mark] | None
    jpeg_b64: str | None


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
                 cfg: InferConfig = InferConfig(), limiter: RateLimiter | None = None,
                 detect_boxes: Callable[[int, int], list[Box]] | None = None) -> None:
        self.state, self.provider, self.cfg = state, provider, cfg
        self.limiter = limiter or RateLimiter(cfg.calls_per_min)
        self._detect_boxes = detect_boxes
        self._call_id = 0
        self._seen_version = 0
        self._seen_frame = 0
        self._failures = 0
        self._emitted = 0  # commands from the current call
        self._marks: dict[int, Mark] | None = None
        self._doubted_version = 0  # intent whose empty "done" we already questioned
        self._barge_in_version = 0  # version cancelled by sustained barge-in speech
        self._prepared: _Prepared | None = None
        self._note = ""

    def _needs_prep(self, frame_id: int) -> bool:
        encoder = getattr(self.provider, "encode_b64", None)
        if not self.provider.numbered and encoder is None:
            return False
        p = self._prepared
        if p is None or p.frame_id != frame_id:
            return True
        return (self.provider.numbered and p.marks is None) or (encoder is not None and p.jpeg_b64 is None)

    @staticmethod
    def _build_prepared(frame: Frame, numbered: bool, encoder, detect_boxes) -> _Prepared:
        if numbered:
            h, w = frame.image.shape[:2]
            uia_boxes = detect_boxes(w, h) if detect_boxes is not None else None
            view, marks = annotate(frame.image, uia_boxes=uia_boxes)
        else:
            view, marks = None, None
        img = frame.image if view is None else view
        jpeg_b64 = encoder(img) if encoder is not None else None
        return _Prepared(frame.id, view, marks, jpeg_b64)

    async def _prepare_frames(self) -> None:
        """Pre-annotate and JPEG-encode the newest frame off the critical path."""
        s = self.state
        while not s.killed:
            await s.signal.wait_for(
                lambda: s.killed or (
                    s.frame is not None
                    and (self._prepared is None or s.speaking or bool(s.instruction))
                    and self._needs_prep(s.frame.id)
                ))
            if s.killed or s.frame is None:
                return
            frame = s.frame
            numbered, encoder = self.provider.numbered, getattr(self.provider, "encode_b64", None)
            if not numbered and encoder is None:
                continue
            self._prepared = await asyncio.to_thread(
                self._build_prepared, frame, numbered, encoder, self._detect_boxes)

    def _should_infer(self) -> bool:
        s = self.state
        if s.frame is None or not s.instruction or s.finished_version == s.intent_version:
            return False
        if s.speaking and s.intent_version == self._barge_in_version:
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
        prep = asyncio.create_task(self._prepare_frames())
        try:
            while True:
                await s.signal.wait_for(lambda: s.killed or self._should_infer())
                if s.killed:
                    return
                version = s.intent_version
                if version != self._seen_version:
                    self._failures, self._note = 0, ""
                if version != self._barge_in_version:
                    self._barge_in_version = 0
                self._call_id += 1
                call_id = self._call_id
                was_final = s.intent_final and not s.speaking
                call = asyncio.create_task(self._call(call_id, version))
                obsolete = asyncio.create_task(self._wait_obsolete(call_id, version, was_final))
                try:
                    await asyncio.wait({call, obsolete}, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    reason = obsolete.result() if obsolete.done() and not obsolete.cancelled() else ""
                    was_running = call.cancel()
                    obsolete.cancel()
                    await asyncio.gather(call, obsolete, return_exceptions=True)
                if was_running:
                    if reason == "barge_in":
                        self._barge_in_version, self._seen_version = version, 0
                    s.log("call_cancelled", call_id=call_id, **({"reason": reason} if reason else {}))
        finally:
            prep.cancel()
            await asyncio.gather(prep, return_exceptions=True)

    async def _wait_obsolete(self, call_id: int, version: int, was_final: bool) -> str:
        """Not cancelled by "done": usage arrives at the end of the stream, and
        cutting it off would undercount tokens on every successful run."""
        s = self.state
        while True:
            await s.signal.wait_for(
                lambda: s.killed or s.intent_version != version or call_id in s.dead_calls
                or (was_final and s.speaking))
            if s.killed or s.intent_version != version or call_id in s.dead_calls:
                return "obsolete"
            try:
                await asyncio.wait_for(
                    s.signal.wait_for(
                        lambda: s.killed or s.intent_version != version or call_id in s.dead_calls
                        or not s.speaking),
                    self.cfg.barge_in_cancel_s,
                )
            except TimeoutError:
                return "barge_in"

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
        note, self._note, self._emitted, self._marks, view, jpeg_b64 = self._note, "", 0, None, None, None
        if s.lost_label:
            note = TARGET_LOST.format(s.lost_label)
        prep = self._prepared
        if (prep is not None and prep.frame_id == frame.id
                and (not self.provider.numbered or prep.marks is not None)):
            view, self._marks, jpeg_b64 = prep.view, prep.marks, prep.jpeg_b64
            if self.provider.numbered:
                s.log("stage", call_id=call_id, name="marks", seconds=0.0)
        elif self.provider.numbered:
            began = time.perf_counter()
            h, w = frame.image.shape[:2]
            uia_boxes = await asyncio.to_thread(self._detect_boxes, w, h) if self._detect_boxes else None
            view, self._marks = await asyncio.to_thread(annotate, frame.image, uia_boxes)
            s.log("stage", call_id=call_id, name="marks", seconds=time.perf_counter() - began)
        request = InferRequest(call_id, frame, s.instruction, s.intent_final,
                               tuple(s.history), view, note, jpeg_b64)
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
