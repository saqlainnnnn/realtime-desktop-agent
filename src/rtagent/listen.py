"""Listen loop: turns speech into one instruction that can still change."""
from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import AsyncIterable
from dataclasses import dataclass

from .speech import CHUNK_MS, Endpointer, make_speech
from .state import AgentState, words

FILLERS = {"um", "uh", "uhm", "umm", "hmm", "hm", "mm", "mhm", "mm-hm", "mm-hmm", "-hm", "-hmm", "er", "ah"}
# Nobody finishes an instruction on these words, so more is coming.
UNFINISHED = {"click", "press", "type", "open", "set", "the", "a", "an", "to", "at", "of", "and",
              "then", "dot", "no", "wait", "with", "into"}
STOP = {("stop",), ("cancel",), ("stop", "it"), ("cancel", "that"), ("cancel", "it"),
        ("never", "mind"), ("nevermind",), ("forget", "it")}
STOP_AT_END = {("never", "mind"), ("nevermind",), ("forget", "it"), ("cancel", "that")}
# Words that signal a follow-up or correction to a just-completed command.
CONTINUATION_ANY = {"no", "wait", "actually", "instead", "sorry", "more", "less", "again",
                    "also", "too", "else", "other", "another", "rather", "meant"}
CONTINUATION_START = {"and", "then", "but", "or", "not", "it", "that", "there", "here"}


@dataclass(frozen=True)
class ListenConfig:
    silence_ms: int = 300
    late_word_s: float = 0.6  # the last word may arrive after the "final" text
    join_s: float = 2.0  # speech this soon after an instruction adds to it
    join_unfinished_s: float = 6.0
    preroll_ms: int = 300  # audio buffered before VAD triggers, keeping leading consonants
    postroll_ms: int = 400  # trailing audio after finalize so the STT decoder flushes late words
    keepalive_s: float = 8.0  # occasional 20 ms frame while idle so the socket stays open


def clean(text: str) -> str:
    return " ".join(w for w in text.split() if w.strip(".,!?;:").casefold() not in FILLERS)


def is_stop(text: str) -> bool:
    """"stop" alone cancels; "click stop" is a button. "never mind" cancels anywhere at the end."""
    spoken = tuple(words(text))
    return spoken in STOP or any(spoken[-len(s):] == s for s in STOP_AT_END)


def is_continuation(text: str) -> bool:
    spoken = words(text)
    return bool(spoken) and (spoken[0] in CONTINUATION_START or any(w in CONTINUATION_ANY for w in spoken))


def join_segments(before: str, current: str) -> str:
    """Join two speech segments while stripping duplicated boundary words or glued suffixes."""
    if not before or not current:
        return before or current
    bt, ct = before.split(), current.split()
    bw, cw = words(before), words(current)
    if len(bt) == len(bw) and len(ct) == len(cw) and bw and cw:
        for k in range(min(len(bw), len(cw)), 0, -1):
            if bw[-k:] == cw[:k]:
                return " ".join(bt + ct[k:])
        # Smallest occasionally glues two words together ("ClickBlue") then repeats the second ("blue").
        if len(bw[-1]) > len(cw[0]) >= 3 and bw[-1].endswith(cw[0]):
            stem = bt[-1][:-len(cw[0])].rstrip(".,!?;:")
            if stem:
                return " ".join(bt[:-1] + [stem] + ct)
    return f"{before} {current}"


class Listener:
    def __init__(self, state: AgentState, cfg: ListenConfig = ListenConfig()) -> None:
        self.state, self.cfg = state, cfg
        self._before = ""  # earlier instruction this speech adds to
        self._maybe_before = ""  # finished instruction: join only if the new speech is a follow-up
        self._closed = ""  # finished segments of the current speech
        self._speaking = False
        self._awaiting = 0  # finalize() replies still to come
        self._acted_on = ""  # last text passed on as final
        self._ended_at = float("-inf")
        self._timer: asyncio.TimerHandle | None = None

    def speech_started(self) -> None:
        self._speaking = self.state.speaking = True
        self._stop_timer()
        unfinished = bool(self._closed and self._text() != self._acted_on)
        window = self.cfg.join_unfinished_s if unfinished else self.cfg.join_s
        previous = self._text()
        if time.perf_counter() - self._ended_at <= window and previous:
            already_done = (not unfinished and self.state.intent_version > 0
                            and self.state.finished_version == self.state.intent_version)
            if already_done:
                self._before, self._maybe_before = "", previous
            else:
                self._before, self._maybe_before = previous, ""
        else:
            self._before = self._maybe_before = self._acted_on = ""  # new request, even if the words repeat
        self._closed = ""
        self.state.log("speech_start", joins=bool(self._before or self._maybe_before))
        self.state.signal.notify()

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
        now = join_segments(self._closed, text)
        if kind != "partial":
            self._closed = now
        if kind == "finalized":
            self._awaiting = max(0, self._awaiting - 1)
        if is_stop(now):
            if self.state.instruction:
                self.state.cancel("you said stop")
            self._before = self._maybe_before = self._closed = self._acted_on = ""
            self._stop_timer()
            return
        if self._maybe_before and words(now):
            if is_continuation(now):
                self._before, self._maybe_before = self._maybe_before, ""
            elif kind != "partial":
                self._maybe_before = self._acted_on = ""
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
        part = self._closed if current is None else current
        prefix = self._before or (self._maybe_before if is_continuation(part) else "")
        return join_segments(prefix, part)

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
    preroll: deque[bytes] = deque(maxlen=max(1, cfg.preroll_ms // CHUNK_MS))
    postroll = 0
    bytes_total = bytes_sent = 0
    last_sent = time.perf_counter()
    async with connect(listener.segment) as speech:
        state.log("listening")
        try:
            async for chunk in audio:
                bytes_total += len(chunk)
                was_speaking = ends.speaking
                if not was_speaking and postroll == 0:
                    preroll.append(chunk)
                event = ends.feed(chunk)
                if event == "start":
                    if postroll == 0:
                        for pre in preroll:
                            await speech.send(pre)
                            bytes_sent += len(pre)
                    else:
                        await speech.send(chunk)
                        bytes_sent += len(chunk)
                    preroll.clear()
                    postroll = 0
                    last_sent = time.perf_counter()
                    listener.speech_started()
                elif event == "end":
                    await speech.send(chunk)
                    bytes_sent += len(chunk)
                    last_sent = time.perf_counter()
                    listener.speech_ended()
                    await speech.finalize()
                    postroll = cfg.postroll_ms // CHUNK_MS
                elif was_speaking:
                    await speech.send(chunk)
                    bytes_sent += len(chunk)
                    last_sent = time.perf_counter()
                elif postroll > 0:
                    await speech.send(chunk)
                    bytes_sent += len(chunk)
                    postroll -= 1
                    last_sent = time.perf_counter()
                elif cfg.keepalive_s > 0 and time.perf_counter() - last_sent >= cfg.keepalive_s:
                    await speech.send(chunk)
                    bytes_sent += len(chunk)
                    last_sent = time.perf_counter()
        finally:
            state.log("audio_stats", bytes_sent=bytes_sent, bytes_total=bytes_total)
