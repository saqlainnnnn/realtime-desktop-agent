"""Listen loop: turns speech into one instruction that can still change."""
from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterable
from dataclasses import dataclass

from .speech import Endpointer, make_speech
from .state import AgentState, words

FILLERS = {"um", "uh", "uhm", "umm", "hmm", "hm", "mm", "mhm", "mm-hm", "mm-hmm", "-hm", "-hmm", "er", "ah"}
# Nobody finishes an instruction on these words, so more is coming.
UNFINISHED = {"click", "press", "type", "open", "set", "the", "a", "an", "to", "at", "of", "and",
              "then", "dot", "no", "wait", "with", "into"}
STOP = {("stop",), ("cancel",), ("stop", "it"), ("cancel", "that"), ("cancel", "it"),
        ("never", "mind"), ("nevermind",), ("forget", "it")}
STOP_AT_END = {("never", "mind"), ("nevermind",), ("forget", "it"), ("cancel", "that")}


@dataclass(frozen=True)
class ListenConfig:
    silence_ms: int = 300
    late_word_s: float = 0.6  # the last word may arrive after the "final" text
    join_s: float = 2.0  # speech this soon after an instruction adds to it
    join_unfinished_s: float = 6.0


def clean(text: str) -> str:
    return " ".join(w for w in text.split() if w.strip(".,!?;:").casefold() not in FILLERS)


def is_stop(text: str) -> bool:
    """"stop" alone cancels; "click stop" is a button. "never mind" cancels anywhere at the end."""
    spoken = tuple(words(text))
    return spoken in STOP or any(spoken[-len(s):] == s for s in STOP_AT_END)


class Listener:
    def __init__(self, state: AgentState, cfg: ListenConfig = ListenConfig()) -> None:
        self.state, self.cfg = state, cfg
        self._before = ""  # earlier instruction this speech adds to
        self._closed = ""  # finished segments of the current speech
        self._speaking = False
        self._awaiting = 0  # finalize() replies still to come
        self._acted_on = ""  # last text passed on as final
        self._ended_at = float("-inf")
        self._timer: asyncio.TimerHandle | None = None

    def speech_started(self) -> None:
        self._speaking = self.state.speaking = True
        self._stop_timer()
        unfinished = self._closed and self._text() != self._acted_on
        window = self.cfg.join_unfinished_s if unfinished else self.cfg.join_s
        if time.perf_counter() - self._ended_at <= window:
            self._before = self._text()
        else:
            self._before = self._acted_on = ""  # new request, even if the words repeat
        self._closed = ""
        self.state.log("speech_start", joins=bool(self._before))

    def speech_ended(self) -> None:
        self._speaking = False
        self._awaiting += 1
        self._ended_at = time.perf_counter()
        self.state.log("speech_end", stopped_at=self._ended_at - self.cfg.silence_ms / 1000)

    def segment(self, text: str, kind: str) -> None:
        self._segment(text, kind)
        if self.state.speaking and not self._speaking and not self._awaiting:
            self.state.speaking = False
            self.state.signal.notify()

    def _segment(self, text: str, kind: str) -> None:
        text = clean(text)
        now = " ".join(filter(None, (self._closed, text)))
        if kind != "partial":
            self._closed = now
        if kind == "finalized":
            self._awaiting = max(0, self._awaiting - 1)
        if is_stop(now):
            if self.state.instruction:
                self.state.cancel("you said stop")
            self._before = self._closed = self._acted_on = ""
            self._stop_timer()
            return
        full = self._text(now)
        if not words(full) or words(full) == words(self._acted_on):
            return  # only a cough or an "um": keep going with the current work
        settled = kind != "partial" and not self._speaking and not self._awaiting
        # One word is a fragment or a mishearing: "Click" once arrived as "Cliff".
        if settled and len(words(full)) > 1 and words(full)[-1] not in UNFINISHED:
            self._stop_timer()
            self._acted_on = full
            self.state.set_instruction(full, True, bool(self._before))
            return
        self.state.set_instruction(full, False, bool(self._before))
        if settled and not self._timer:
            self._timer = asyncio.get_running_loop().call_later(self.cfg.late_word_s, self._still_unfinished)

    def _text(self, current: str | None = None) -> str:
        return " ".join(filter(None, (self._before, self._closed if current is None else current)))

    def _still_unfinished(self) -> None:
        self._timer = None
        self.state.log("incomplete", text=self._text())

    def _stop_timer(self) -> None:
        if self._timer:
            self._timer.cancel()
            self._timer = None


async def listen(state: AgentState, audio: AsyncIterable[bytes],
                 cfg: ListenConfig = ListenConfig(), connect=make_speech) -> None:
    listener, ends = Listener(state, cfg), Endpointer(cfg.silence_ms)
    async with connect(listener.segment) as speech:
        state.log("listening")
        async for chunk in audio:
            await speech.send(chunk)
            event = ends.feed(chunk)
            if event == "start":
                listener.speech_started()
            elif event == "end":
                listener.speech_ended()
                await speech.finalize()
