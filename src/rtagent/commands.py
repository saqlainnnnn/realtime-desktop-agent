"""Command schema, incremental JSONL parsing, and safety classification."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import numpy as np

from .marks import Mark


@dataclass(frozen=True, eq=False)
class Frame:
    id: int
    ts: float
    image: np.ndarray  # H x W x 3, uint8, screen pixels


class InvalidCommand(ValueError):
    pass


POINTER = {"click", "double_click", "move"}
ACTIONS = POINTER | {"scroll", "type", "key", "done"}
# The only actions allowed before the user has finished speaking.
REVERSIBLE = {"move", "scroll"}
RISKY_KEYS = {"enter", "return", "delete", "ctrl+enter", "alt+f4", "ctrl+w", "ctrl+d"}
DESTRUCTIVE = re.compile(
    r"\b(send|submit order|delete|remove|erase|discard|pay|buy|purchase|order|"
    r"checkout|transfer|publish|post|uninstall|format|sign out|log out)\b",
    re.I,
)


@dataclass(frozen=True)
class Command:
    action: str
    frame: Frame = field(repr=False)  # the frame the model was looking at
    intent_version: int
    call_id: int
    x: int | None = None
    y: int | None = None
    text: str = ""
    key: str = ""
    dy: int = 0
    label: str = ""  # what the model believes it is acting on
    flagged: bool = False  # the model itself called it destructive

    @property
    def reversible(self) -> bool:
        return self.action in REVERSIBLE

    @property
    def destructive(self) -> bool:
        if self.action in {"move", "scroll", "done"}:
            return False
        # A labelled Enter is judged on its label; other risky keys always ask.
        risky_key = self.action == "key" and self.key in RISKY_KEYS - {"enter", "return"}
        return self.flagged or risky_key or bool(DESTRUCTIVE.search(self.label))


def _number(obj: dict, name: str) -> float:
    v = obj.get(name)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or abs(v) > 1e6:
        raise InvalidCommand(f"{name} must be a number")
    return v


def parse_command(line: str, frame: Frame, intent_version: int, call_id: int,
                  marks: dict[int, Mark] | None = None) -> Command:
    """Turn one untrusted model line into a Command, or raise InvalidCommand.

    With marks, targets are given as a mark number; without, as pixel x and y."""
    try:
        obj = json.loads(line)
    except (json.JSONDecodeError, RecursionError) as e:
        raise InvalidCommand(f"bad JSON: {e}") from e
    if not isinstance(obj, dict) or not isinstance(obj.get("action"), str):
        raise InvalidCommand("expected an object with an action")
    action = obj["action"]
    if action not in ACTIONS:
        raise InvalidCommand(f"unknown action {action!r}")
    label = obj.get("label", "")
    if not isinstance(label, str):
        raise InvalidCommand("label must be a string")
    kw: dict = {"label": label, "flagged": obj.get("destructive") is True}

    if marks is not None:
        if action in POINTER | {"type"} or "mark" in obj:
            mark = marks.get(int(_number(obj, "mark")))
            if mark is None:
                raise InvalidCommand(f"there is no mark {obj['mark']}")
            kw["x"], kw["y"] = mark.center
    elif action in POINTER or "x" in obj or "y" in obj:
        kw["x"], kw["y"] = round(_number(obj, "x")), round(_number(obj, "y"))
        h, w = frame.image.shape[:2]
        if not (0 <= kw["x"] < w and 0 <= kw["y"] < h):
            raise InvalidCommand("target is off screen")
    if action == "scroll":
        kw["dy"] = round(_number(obj, "dy"))
    if action == "type":
        text = obj.get("text")
        if not isinstance(text, str) or not text:
            raise InvalidCommand("type needs text")
        if any(ord(c) < 32 for c in text):
            # A newline would press Enter without passing the Enter checks.
            raise InvalidCommand("type may not contain control characters")
        kw["text"] = text
    if action == "key":
        key = obj.get("key")
        if not isinstance(key, str) or not key:
            raise InvalidCommand("key needs a key name")
        kw["key"] = key.lower().replace(" ", "")
    needs_label = action in {"click", "double_click"} or kw.get("key") in RISKY_KEYS
    if needs_label and not label.strip():
        # Without a label we cannot tell whether it is destructive.
        raise InvalidCommand(f"{action} needs a label")
    return Command(action, frame, intent_version, call_id, **kw)


class JsonlBuffer:
    """Yields each line the moment its newline arrives."""

    def __init__(self) -> None:
        self._buf = ""

    @staticmethod
    def _keep(line: str) -> bool:
        return bool(line) and not line.startswith("```")

    def feed(self, chunk: str) -> list[str]:
        self._buf += chunk
        *lines, self._buf = self._buf.split("\n")
        return [s for s in map(str.strip, lines) if self._keep(s)]

    def close(self) -> list[str]:
        """The last line may arrive without a trailing newline."""
        line, self._buf = self._buf.strip(), ""
        return [line] if self._keep(line) else []
