"""Windows UI Automation control finder, with safe fallback to pixels.

Queries the foreground window's interactive controls in a single cached COM call
(`FindAllBuildCache`) on a dedicated MTA thread so it stays fast (~10-25 ms) and
never collides with dxcam or tkinter COM apartments."""
from __future__ import annotations

import ctypes
import sys
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor

Box = tuple[int, int, int, int]

# Interactive UIA ControlType IDs (UIAutomationClient.h).
INTERACTIVE_CONTROL_TYPES = (
    50000,  # Button
    50002,  # CheckBox
    50003,  # ComboBox
    50004,  # Edit
    50005,  # Hyperlink
    50007,  # ListItem
    50011,  # MenuItem
    50013,  # RadioButton
    50015,  # Slider
    50019,  # TabItem
    50024,  # TreeItem
    50031,  # SplitButton
)


def filter_uia_boxes(rects: Iterable[tuple[int, int, int, int]], width: int, height: int) -> list[Box]:
    """Clip UIA rectangles to the screen and drop degenerate or full-window containers."""
    kept: list[Box] = []
    for l, t, r, b in rects:
        x0, y0 = max(0, int(l)), max(0, int(t))
        x1, y1 = min(width, int(r)), min(height, int(b))
        bw, bh = x1 - x0, y1 - y0
        if bw < 10 or bh < 10:
            continue
        if bw > width * 0.9 and bh > height * 0.85:
            continue
        kept.append((x0, y0, x1, y1))
    return kept


class UiaFinder:
    """Finds interactive controls in the foreground Windows app via UI Automation."""

    def __init__(self, timeout_s: float = 0.08) -> None:
        self._timeout_s = timeout_s
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="uia") if sys.platform == "win32" else None
        self._com = None

    def _init_com(self):
        if self._com is not None:
            return self._com
        import comtypes
        import comtypes.client

        comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
        mod = comtypes.client.GetModule("UIAutomationCore.dll")
        uia = comtypes.client.CreateObject(
            "{ff48dba4-60ef-4201-aa87-54103eef594e}", interface=mod.IUIAutomation
        )
        type_conds = [uia.CreatePropertyCondition(30003, cid) for cid in INTERACTIVE_CONTROL_TYPES]
        any_type = type_conds[0]
        for cond in type_conds[1:]:
            any_type = uia.CreateOrCondition(any_type, cond)
        visible = uia.CreatePropertyCondition(30022, False)  # IsOffscreen == False
        enabled = uia.CreatePropertyCondition(30010, True)   # IsEnabled == True
        condition = uia.CreateAndCondition(any_type, uia.CreateAndCondition(visible, enabled))
        cache = uia.CreateCacheRequest()
        cache.AddProperty(30001)  # BoundingRectangle
        self._com = (mod, uia, condition, cache)
        return self._com

    def _query(self, width: int, height: int) -> list[Box]:
        hwnd = ctypes.windll.user32.GetForegroundWindow()
        if not hwnd:
            return []
        mod, uia, condition, cache = self._init_com()
        root = uia.ElementFromHandle(hwnd)
        if not root:
            return []
        found = root.FindAllBuildCache(mod.TreeScope_Subtree, condition, cache)
        if not found:
            return []
        rects = []
        for i in range(found.Length):
            r = found.GetElement(i).CachedBoundingRectangle
            rects.append((r.left, r.top, r.right, r.bottom))
        return filter_uia_boxes(rects, width, height)

    def find(self, width: int, height: int) -> list[Box]:
        if self._pool is None:
            return []
        try:
            return self._pool.submit(self._query, width, height).result(timeout=self._timeout_s)
        except Exception:
            return []

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
