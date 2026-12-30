"""Is the thing the model saw still where the model saw it?"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class StalenessConfig:
    half: int = 24  # patch half-size, px
    radius: int = 320  # how far to look for a moved target, px
    pixel_delta: int = 25  # per-channel difference that counts as changed
    max_changed: float = 0.02  # tolerates a caret blink, catches a new label
    max_changed_moved: float = 0.005  # strict enough to reject another label after 1px shift forgiveness
    min_std: float = 4.0  # flatter patches match anywhere, so never relocate them
    min_score: float = 0.9
    ambiguity: float = 0.03  # runner-up this close to the best means a twin


@dataclass(frozen=True)
class TargetCheck:
    status: str  # "ok", "moved" or "lost"
    x: int = 0
    y: int = 0
    reason: str = ""


def changed_fraction(a: np.ndarray, b: np.ndarray, delta: int) -> float:
    return float((cv2.absdiff(a, b).max(axis=2) > delta).mean())


def differs(a: np.ndarray, b: np.ndarray, delta: int) -> float:
    """Changed fraction that forgives one pixel of shift. With display scaling, Windows
    draws the same text slightly differently at every position."""
    k, d = np.ones((3, 3), np.uint8), (delta,) * 4

    def outside(a, b):
        return ((b > cv2.add(cv2.dilate(a, k), d)) | (b < cv2.subtract(cv2.erode(a, k), d))).any(axis=2)
    return float((outside(a, b) | outside(b, a)).mean())


def check_target(
    source: np.ndarray, current: np.ndarray, x: int, y: int,
    cfg: StalenessConfig = StalenessConfig(),
) -> TargetCheck:
    if source.shape != current.shape:
        return TargetCheck("lost", reason="screen size changed")
    h, w = source.shape[:2]
    x0, x1 = max(0, x - cfg.half), min(w, x + cfg.half)
    y0, y1 = max(0, y - cfg.half), min(h, y + cfg.half)
    patch = source[y0:y1, x0:x1]
    if changed_fraction(patch, current[y0:y1, x0:x1], cfg.pixel_delta) <= cfg.max_changed:
        return TargetCheck("ok", x, y)
    if patch.std(axis=(0, 1)).max() < cfg.min_std:
        return TargetCheck("lost", reason="changed, and too plain to relocate")

    sx0, sy0 = max(0, x0 - cfg.radius), max(0, y0 - cfg.radius)
    area = current[sy0:min(h, y1 + cfg.radius), sx0:min(w, x1 + cfg.radius)]
    # Search in grey, a third of the work; the colours are compared below.
    grey = lambda image: cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scores = cv2.matchTemplate(grey(area), grey(patch), cv2.TM_CCOEFF_NORMED)
    _, best, _, (bx, by) = cv2.minMaxLoc(scores)
    if best < cfg.min_score:
        return TargetCheck("lost", reason="not found nearby")
    ph, pw = patch.shape[:2]
    # Correlation ignores brightness, so confirm on actual pixels too.
    found = area[by:by + ph, bx:bx + pw]
    if differs(patch, found, cfg.pixel_delta) > cfg.max_changed_moved:
        return TargetCheck("lost", reason="best match looks different")
    scores[max(0, by - ph // 2):by + ph // 2 + 1, max(0, bx - pw // 2):bx + pw // 2 + 1] = -1
    if scores.max() >= best - cfg.ambiguity:
        return TargetCheck("lost", reason="several identical matches")
    return TargetCheck("moved", x + sx0 + bx - x0, y + sy0 + by - y0)


def warm_up() -> None:
    """The first search in a process is several times slower; do it before it matters."""
    a = np.random.default_rng(0).integers(0, 255, (600, 600, 3), np.uint8)
    check_target(a, np.roll(a, 9, axis=1), 300, 300)
