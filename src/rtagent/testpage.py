"""A test page, full screen in its own temporary browser."""
from __future__ import annotations

import asyncio
import ctypes
import subprocess
import tempfile
from contextlib import asynccontextmanager

from .pageserver import PageServer

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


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


def covered_by(hwnd: int) -> str:
    """The kind of window hiding part of this one on the primary monitor, or "" if none.
    Never the title: titles can be private, and logs get published."""
    user32 = ctypes.windll.user32
    user32.WindowFromPoint.argtypes, user32.WindowFromPoint.restype = [ctypes.c_int64], ctypes.c_void_p
    user32.GetAncestor.argtypes, user32.GetAncestor.restype = [ctypes.c_void_p, ctypes.c_uint], ctypes.c_void_p
    user32.GetClassNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
    w, h = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    for fx in (0.02, 0.25, 0.5, 0.75, 0.98):
        for fy in (0.02, 0.25, 0.5, 0.75, 0.98):
            x, y = int(w * fx), int(h * fy)
            top = user32.GetAncestor(user32.WindowFromPoint(x | y << 32), 2)
            if top != hwnd:
                name = ctypes.create_unicode_buffer(100)
                user32.GetClassNameW(top, name, 100)
                return f"{name.value or 'unknown window'} at {x},{y}"
    return ""


@asynccontextmanager
async def kiosk(task: str, run: str, seed: int):
    """Yields the page server, the page's own report of where its buttons are, and a
    check that names whatever covers the page, and a way to put it back in front. Raises if the page never gets in front."""
    from .win import make_dpi_aware
    make_dpi_aware()
    server = PageServer()
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
            chrome = subprocess.Popen(
                [CHROME, "--kiosk", "--no-first-run", "--no-default-browser-check",
                 f"--user-data-dir={profile}", server.page(task, run, seed)])
            try:
                await until(lambda: server.of(run, "ready"), 20)
                title = "rtagent " + server.url.removeprefix("http://")
                await until(lambda: find_window(title))
                hwnd = find_window(title)

                async def to_front() -> None:
                    """Also needed after a long wait: the taskbar likes to come back."""
                    if not covered_by(hwnd):
                        return
                    bring_to_front(hwnd)
                    try:
                        await until(lambda: not covered_by(hwnd), 5)
                    except TimeoutError:
                        raise SystemExit("The test page is not in front of everything, so nothing was "
                                         "sent or clicked. Close other always-on-top windows and retry.") from None
                    await asyncio.sleep(0.7)  # let the animation finish
                bring_to_front(hwnd)
                await to_front()
                await asyncio.sleep(0.7)
                yield server, server.of(run, "ready")[-1], lambda: covered_by(hwnd), to_front
            finally:
                chrome.terminate()
                chrome.wait(5)
    finally:
        server.close()
