"""The model interface, and a scripted mock."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .commands import Frame


@dataclass(frozen=True)
class InferRequest:
    call_id: int
    frame: Frame
    instruction: str
    final: bool
    history: tuple[str, ...] = ()
    view: np.ndarray | None = None  # the screenshot with numbered marks
    note: str = ""
    jpeg_b64: str | None = None  # pre-encoded image payload, if prepared ahead of time

    @property
    def image(self) -> np.ndarray:
        return self.frame.image if self.view is None else self.view


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int
    cached_tokens: int = 0


@dataclass(frozen=True)
class Stage:
    """How long one part of a call took, for the latency breakdown."""
    name: str
    seconds: float


class ModelProvider(Protocol):
    name: str
    numbered: bool  # targets are mark numbers; otherwise pixel coordinates
    mocked: bool  # benchmark reports must label mocked runs

    async def warm(self) -> None:
        """Connect ahead of time, so the first instruction does not pay for it."""
        ...

    def stream(self, request: InferRequest) -> AsyncIterator[str | Usage | Stage]:
        """Yield text as it arrives, then a Usage if known. Stages may come any time. Closing the iterator
        must abort the underlying request."""
        ...


class MockProvider:
    name = "mock"
    numbered = False
    mocked = True

    def __init__(
        self, script: Callable[[InferRequest], Sequence[str]],
        first_token_s: float = 0.0, chunk_s: float = 0.0, chunk_chars: int = 16,
    ) -> None:
        self.script = script
        self.first_token_s, self.chunk_s, self.chunk_chars = first_token_s, chunk_s, chunk_chars
        self.requests: list[InferRequest] = []
        self.completed: list[int] = []
        self.aborted: list[int] = []

    async def warm(self) -> None:
        pass

    async def stream(self, request: InferRequest) -> AsyncIterator[str | Usage]:
        self.requests.append(request)
        finished = False
        try:
            await asyncio.sleep(self.first_token_s)
            text = "".join(line + "\n" for line in self.script(request))
            for i in range(0, len(text), self.chunk_chars):
                yield text[i:i + self.chunk_chars]
                await asyncio.sleep(self.chunk_s)
            finished = True
        finally:
            (self.completed if finished else self.aborted).append(request.call_id)
