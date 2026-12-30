"""Numbered marks: find clickable controls and number them, so the model can say
"4" instead of guessing coordinates. Uses Windows UI Automation when available,
with OpenCV pixel detection as fallback."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

COLOR = (200, 0, 200)  # magenta (BGR): rare in real interfaces


@dataclass(frozen=True)
class Mark:
    number: int
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def center(self) -> tuple[int, int]:
        return (self.x0 + self.x1) // 2, (self.y0 + self.y1) // 2


Box = tuple[int, int, int, int]


def _boxes(edges: np.ndarray) -> list[Box]:
    """Buttons and input fields: closed, roughly rectangular outlines."""
    found = []
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if 24 <= w <= 700 and 18 <= h <= 90 and w >= h * 0.8 and cv2.contourArea(c) >= 0.8 * w * h:
            found.append((x, y, x + w, y + h))
    return found


def _text(edges: np.ndarray) -> list[Box]:
    """Links and menu items: letters joined sideways into one blob per phrase."""
    joined = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 13), np.uint8))
    found = []
    _, _, stats, _ = cv2.connectedComponentsWithStats(joined)
    for x, y, w, h, area in stats[1:]:
        if 14 <= w <= 500 and 8 <= h <= 40 and area >= 0.35 * w * h:
            found.append((int(x), int(y), int(x + w), int(y + h)))
    return found


def _overlap(a: Box, b: Box) -> float:
    """Shared area, as a fraction of the smaller box."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / min(area(a), area(b))


def _intersects(a: Box, b: Box) -> int:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0


def find_marks(image: np.ndarray, limit: int = 99, uia_boxes: Sequence[Box] | None = None) -> list[Mark]:
    edges = cv2.Canny(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 40, 120)
    kept: list[Box] = []
    size = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    if uia_boxes:
        # UIA controls first, smallest first so leaf buttons are not swallowed by enclosing rows.
        for box in sorted(uia_boxes, key=size):
            if len(kept) < limit and all(_overlap(box, k) < 0.7 for k in kept):
                kept.append(box)
        # Supplement with clear pixel outlines for custom-drawn controls; skip noisy text blobs when UIA is rich.
        groups = (_boxes(cv2.dilate(edges, np.ones((2, 2), np.uint8))),)
        if len(kept) < 4:
            groups = (*groups, _text(edges))
    else:
        # Pixel-only fallback: outlines first, largest first so a button's label stays inside its box.
        groups = (_boxes(cv2.dilate(edges, np.ones((2, 2), np.uint8))), _text(edges))
    for group in groups:
        for box in sorted(group, key=size, reverse=True):
            if len(kept) < limit and all(_overlap(box, k) < 0.5 for k in kept):
                kept.append(box)
    kept.sort(key=lambda b: (b[1] // 30, b[0]))  # reading order
    return [Mark(i, *box) for i, box in enumerate(kept, 1)]


def annotate(image: np.ndarray, uia_boxes: Sequence[Box] | None = None) -> tuple[np.ndarray, dict[int, Mark]]:
    """What the model is shown, and what each number means."""
    marks = find_marks(image, uia_boxes=uia_boxes)
    return draw_marks(image, marks), {m.number: m for m in marks}


def place_tag(m: Mark, tag_w: int, tag_h: int, img_w: int, img_h: int, placed: list[Box]) -> Box:
    """Pick a tag box near `m` that stays in frame and avoids overlapping earlier tags."""
    cy = m.center[1]
    candidates = [
        (m.x0 - tag_w - 2, cy - tag_h // 2),              # left of element (default)
        (m.x0, m.y0 - tag_h - 2),                         # above top-left
        (m.x1 - tag_w, m.y0 - tag_h - 2),                 # above top-right
        (m.x0 + 2, m.y0 + 2),                             # inside top-left fallback
    ]
    best: Box | None = None
    best_cost = float("inf")
    for idx, (x0, y0) in enumerate(candidates):
        cx0 = max(0, min(img_w - tag_w, x0))
        cy0 = max(0, min(img_h - tag_h, y0))
        box = (cx0, cy0, cx0 + tag_w, cy0 + tag_h)
        overlap = sum(_intersects(box, p) for p in placed)
        # Prefer zero-overlap candidates in priority order; nudge penalty for clipping.
        clipped = int(cx0 != x0 or cy0 != y0)
        cost = overlap * 1000 + clipped * 10 + idx
        if overlap == 0 and clipped == 0:
            return box
        if cost < best_cost:
            best_cost, best = cost, box
    assert best is not None
    return best


def draw_marks(image: np.ndarray, marks: list[Mark]) -> np.ndarray:
    """A copy with an outline and non-overlapping number tag per mark."""
    out, font = image.copy(), cv2.FONT_HERSHEY_SIMPLEX
    h, w = out.shape[:2]
    scale = 0.55 if len(marks) > 25 else 0.7
    placed: list[Box] = []
    for m in marks:
        cv2.rectangle(out, (m.x0 - 2, m.y0 - 2), (m.x1 + 1, m.y1 + 1), COLOR, 2)
        text = str(m.number)
        (tw, th), _ = cv2.getTextSize(text, font, scale, 2)
        tag_w, tag_h = tw + 8, th + 10
        x0, y0, x1, y1 = place_tag(m, tag_w, tag_h, w, h, placed)
        placed.append((x0, y0, x1, y1))
        cv2.rectangle(out, (x0, y0), (x1, y1), COLOR, -1)
        cv2.putText(out, text, (x0 + 4, y1 - 5), font, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return out
