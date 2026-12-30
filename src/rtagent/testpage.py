"""A test page, full screen in its own temporary browser."""
from __future__ import annotations

import asyncio
import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from .pageserver import PageServer


def find_chrome() -> str:
    """Locate Chrome (or Edge fallback) via RTAGENT_CHROME, standard Windows dirs, or PATH."""
    if env := os.environ.get("RTAGENT_CHROME"):
        if Path(env).is_file():
            return env
        raise FileNotFoundError(f"RTAGENT_CHROME does not exist: {env}")
    roots = [
        os.environ.get("PROGRAMFILES", r"C:\Program Files"),
        os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
        os.environ.get("LOCALAPPDATA", ""),
    ]
    rels = (
        ("Google", "Chrome", "Application", "chrome.exe"),
        ("Microsoft", "Edge", "Application", "msedge.exe"),
    )
    for root in roots:
        if not root:
            continue
        for rel in rels:
            candidate = Path(root, *rel)
            if candidate.is_file():
                return str(candidate)
    for name in ("chrome", "chrome.exe", "google-chrome", "msedge", "msedge.exe"):
        if found := shutil.which(name):
            return found
    raise FileNotFoundError("Chrome or Edge not found. Install Google Chrome or set RTAGENT_CHROME.")


async def until(pred, timeout: float = 10) -> None:
    async with asyncio.timeout(timeout):
        while not pred():
            await asyncio.sleep(0.01)


def find_window(title: str) -> int:
    """The top-level window whose title starts with this, or 0."""
    user32, found = ctypes.windll.user32, []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def look(hwnd, _):
        text = ctypes.create_unicode_buffer(200)
        user32.GetWindowTextW(ctypes.c_void_p(hwnd), text, 200)
        if text.value.startswith(title) and user32.IsWindowVisible(ctypes.c_void_p(hwnd)):
            found.append(hwnd)
        return True
    user32.EnumWindows(look, None)
    return found[0] if found else 0


def bring_to_front(hwnd: int) -> None:
    # Always-on-top works even when Windows refuses to hand over the focus, which
    # is what happens when the command is typed in another window.
    ctypes.windll.user32.SetWindowPos(
        ctypes.c_void_p(hwnd), ctypes.c_void_p(-1), 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0040)


TASKBAR_CLASSES = {"Shell_TrayWnd", "Shell_SecondaryTrayWnd", "NotifyIconOverflowWindow"}


def _sample_covering(hwnd: int, w: int, h: int, probe, *, skip_taskbar: bool = False) -> tuple[str, int, int] | None:
    for fx in (0.02, 0.25, 0.5, 0.75, 0.98):
        for fy in (0.02, 0.25, 0.5, 0.75, 0.98):
            x, y = int(w * fx), int(h * fy)
            top, cls = probe(x, y)
            if top != hwnd and not (skip_taskbar and cls in TASKBAR_CLASSES):
                return cls or "unknown window", x, y
    return None


def check_covered(hwnd: int, w: int, h: int, probe, raise_front, ignore_taskbar: bool = False) -> str:
    """Return the window class hiding `hwnd`, or "". Recovers once if the taskbar popped up."""
    hit = _sample_covering(hwnd, w, h, probe)
    if hit is None:
        return ""
    cls, x, y = hit
    if cls in TASKBAR_CLASSES:
        raise_front()
        hit = _sample_covering(hwnd, w, h, probe, skip_taskbar=ignore_taskbar)
        if hit is None:
            return ""
        cls, x, y = hit
    return f"{cls} at {x},{y}"


def covered_by(hwnd: int, ignore_taskbar: bool = False) -> str:
    """The kind of window hiding part of this one on the primary monitor, or "" if none.
    Never the title: titles can be private, and logs get published."""
    user32 = ctypes.windll.user32
    user32.WindowFromPoint.argtypes, user32.WindowFromPoint.restype = [ctypes.c_int64], ctypes.c_void_p
    user32.GetAncestor.argtypes, user32.GetAncestor.restype = [ctypes.c_void_p, ctypes.c_uint], ctypes.c_void_p
    user32.GetClassNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
    w, h = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)

    def probe(x: int, y: int) -> tuple[int, str]:
        top = user32.GetAncestor(user32.WindowFromPoint(x | y << 32), 2)
        if top == hwnd:
            return top, ""
        name = ctypes.create_unicode_buffer(100)
        user32.GetClassNameW(top, name, 100)
        return top, name.value

    return check_covered(hwnd, w, h, probe, lambda: bring_to_front(hwnd), ignore_taskbar=ignore_taskbar)


@asynccontextmanager
async def kiosk(task: str, run: str, seed: int, ignore_taskbar: bool = False):
    """Yields the page server, the page's own report of where its buttons are, and a
    check that names whatever covers the page, and a way to put it back in front. Raises if the page never gets in front."""
    from .win import make_dpi_aware
    make_dpi_aware()
    server = PageServer()
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
            chrome = subprocess.Popen(
                [find_chrome(), "--kiosk", "--no-first-run", "--no-default-browser-check",
                 f"--user-data-dir={profile}", server.page(task, run, seed)])
            try:
                await until(lambda: server.of(run, "ready"), 20)
                title = "rtagent " + server.url.removeprefix("http://")
                await until(lambda: find_window(title), 20)
                hwnd = find_window(title)

                async def to_front() -> None:
                    """Also needed after a long wait: the taskbar likes to come back."""
                    if not covered_by(hwnd, ignore_taskbar=ignore_taskbar):
                        return
                    for _ in range(15):
                        bring_to_front(hwnd)
                        await asyncio.sleep(0.3)
                        if not covered_by(hwnd, ignore_taskbar=ignore_taskbar):
                            await asyncio.sleep(0.5)  # let the animation finish
                            return
                    why = covered_by(hwnd, ignore_taskbar=ignore_taskbar)
                    raise SystemExit(
                        f"The test page is covered by {why}, so nothing was sent or clicked. "
                        "Close other always-on-top windows and retry."
                    )
                bring_to_front(hwnd)
                await to_front()
                await asyncio.sleep(0.5)
                yield server, server.of(run, "ready")[-1], lambda: covered_by(hwnd, ignore_taskbar=ignore_taskbar), to_front
            finally:
                if sys.platform == "win32":
                    # chrome.terminate() only kills the launcher PID and orphans GPU/renderer children.
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(chrome.pid)],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
                    )
                else:
                    chrome.terminate()
                try:
                    chrome.wait(5)
                except subprocess.TimeoutExpired:
                    chrome.kill()
    finally:
        server.close()
