"""Numbered marks: find things that look clickable and number them, so the model
can say "4" instead of guessing coordinates. Pixels only, no accessibility tree."""
from __future__ import annotations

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


def find_marks(image: np.ndarray, limit: int = 99) -> list[Mark]:
    edges = cv2.Canny(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 40, 120)
    kept: list[Box] = []
    size = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    # Outlines first, largest first: text inside a button is the button's label.
    outlines = _boxes(cv2.dilate(edges, np.ones((2, 2), np.uint8)))
    for group in (outlines, _text(edges)):
        for box in sorted(group, key=size, reverse=True):
            if len(kept) < limit and all(_overlap(box, k) < 0.5 for k in kept):
                kept.append(box)
    kept.sort(key=lambda b: (b[1] // 30, b[0]))  # reading order
    return [Mark(i, *box) for i, box in enumerate(kept, 1)]


def annotate(image: np.ndarray) -> tuple[np.ndarray, dict[int, Mark]]:
    """What the model is shown, and what each number means."""
    marks = find_marks(image)
    return draw_marks(image, marks), {m.number: m for m in marks}


def draw_marks(image: np.ndarray, marks: list[Mark]) -> np.ndarray:
    """A copy with an outline and number per mark. Tags sit outside the element,
    on its left, so they do not hide its text."""
    out, font = image.copy(), cv2.FONT_HERSHEY_SIMPLEX
    for m in marks:
        cv2.rectangle(out, (m.x0 - 2, m.y0 - 2), (m.x1 + 1, m.y1 + 1), COLOR, 2)
        text = str(m.number)
        (tw, th), _ = cv2.getTextSize(text, font, 0.7, 2)
        right = max(tw + 8, m.x0 - 2)
        cy = m.center[1]
        cv2.rectangle(out, (right - tw - 8, cy - th // 2 - 5), (right, cy + th // 2 + 5), COLOR, -1)
        cv2.putText(out, text, (right - tw - 4, cy + th // 2), font, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out
