"""Observe loop: publish a frame only when the screen changed meaningfully."""
from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import cv2
import numpy as np

from .commands import Frame
from .state import AgentState


@dataclass(frozen=True)
class ObserveConfig:
    fps: int = 30
    width: int = 480  # compare small grey copies: fast, and hides tiny changes
    pixel_delta: int = 20
    min_pixels: int = 40  # above a caret blink or a clock tick
    min_pixels_after_action: int = 8  # our own action may change very little


class ChangeDetector:
    """Compares with the last *published* frame, so slow changes still add up."""

    def __init__(self, cfg: ObserveConfig) -> None:
        self.cfg = cfg
        self._last: np.ndarray | None = None

    def changed(self, image: np.ndarray, sensitive: bool = False) -> bool:
        h, w = image.shape[:2]
        size = (self.cfg.width, max(1, round(h * self.cfg.width / w)))
        small = cv2.cvtColor(cv2.resize(image, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if self._last is not None and self._last.shape == small.shape:
            n = int((cv2.absdiff(small, self._last) > self.cfg.pixel_delta).sum())
            if n < (self.cfg.min_pixels_after_action if sensitive else self.cfg.min_pixels):
                return False
        self._last = small
        return True


class Observer:
    def __init__(self, state: AgentState, capture: Callable[[], Awaitable[Frame]],
                 cfg: ObserveConfig = ObserveConfig()) -> None:
        self.state, self.capture, self.cfg = state, capture, cfg

    async def run(self) -> None:
        s, detector, published, last_id = self.state, ChangeDetector(self.cfg), 0.0, 0
        while not s.killed:
            began = time.perf_counter()
            frame = await self.capture()
            if frame.id != last_id:
                last_id = frame.id
                acted = s.last_action_ts > published
                if await asyncio.to_thread(detector.changed, frame.image, acted):
                    published = frame.ts
                    s.put_frame(frame)
            await asyncio.sleep(max(0.0, 1 / self.cfg.fps - (time.perf_counter() - began)))
