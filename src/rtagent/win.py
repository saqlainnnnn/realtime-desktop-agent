"""Windows screen capture, mouse, keyboard and global hotkeys."""
from __future__ import annotations

import asyncio
import ctypes
import gc
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes

from .commands import Frame

VK = {"enter": 0x0D, "return": 0x0D, "tab": 0x09, "esc": 0x1B, "escape": 0x1B, "space": 0x20,
      "backspace": 0x08, "delete": 0x2E, "home": 0x24, "end": 0x23, "pageup": 0x21,
      "pagedown": 0x22, "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
      "ctrl": 0x11, "alt": 0x12, "shift": 0x10, "win": 0x5B,
      **{f"f{i}": 0x6F + i for i in range(1, 13)}}
EXTENDED = {0x2E, 0x24, 0x23, 0x21, 0x22, 0x25, 0x26, 0x27, 0x28, 0x5B}


def key_codes(combo: str) -> list[int]:
    codes = []
    for part in combo.lower().split("+"):
        if part in VK:
            codes.append(VK[part])
        elif len(part) == 1 and part.isascii() and part.isalnum():
            codes.append(ord(part.upper()))
        else:
            raise ValueError(f"unknown key {part!r}")
    return codes


def make_dpi_aware() -> None:
    """Without this, display scaling makes screenshots and clicks disagree."""
    ctypes.windll.shcore.SetProcessDpiAwareness(2)  # harmless if already set


class Screen:
    """Primary-monitor capture. All grabs share one thread; dxcam is not thread-safe."""

    def __init__(self, hide: tuple[int, int, int, int] | None = None) -> None:
        """hide: x0, y0, x1, y1 of our own captions, blanked before anyone sees the image."""
        import dxcam
        self._hide = hide
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="capture")
        self._camera = self._pool.submit(dxcam.create, output_color="BGR").result()
        self._last: Frame | None = None

    def _grab(self) -> Frame:
        deadline = time.perf_counter() + 2
        while True:
            ts = time.perf_counter()
            try:
                image = self._camera.grab()
                if image is not None:
                    image = image.copy()
                    if self._hide:
                        x0, y0, x1, y1 = self._hide
                        image[y0:y1, x0:x1] = 128
                    self._last = Frame(self._last.id + 1 if self._last else 1, ts, image)
            except MemoryError:
                gc.collect()
                if self._last:
                    return self._last
                if ts > deadline:
                    raise
                time.sleep(0.02)
                continue
            if self._last:
                return self._last  # None from dxcam means nothing changed
            if ts > deadline:
                raise RuntimeError("no screen image; is the display on and unlocked?")
            time.sleep(0.01)

    async def capture(self) -> Frame:
        return await asyncio.get_running_loop().run_in_executor(self._pool, self._grab)

    def close(self) -> None:
        def release() -> None:
            # dxcam 0.3's release() frees its COM objects by hand, and comtypes then
            # frees them again: a crash. Skip dxcam's, and drop the last reference on
            # the thread that created them.
            self._camera.release = lambda: None
            self._camera = None
            gc.collect()
        self._pool.submit(release).result()
        self._pool.shutdown()


class _Mouse(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("data", wintypes.DWORD),
                ("flags", wintypes.DWORD), ("time", wintypes.DWORD), ("extra", ctypes.c_size_t)]


class _Key(ctypes.Structure):
    _fields_ = [("vk", wintypes.WORD), ("scan", wintypes.WORD), ("flags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("extra", ctypes.c_size_t)]


class _Union(ctypes.Union):
    _fields_ = [("mouse", _Mouse), ("key", _Key)]


class _Input(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _Union)]


class WindowsInput:
    def __init__(self) -> None:
        user32 = ctypes.windll.user32
        self._size = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)

    @staticmethod
    def _send(events: list[_Input]) -> None:
        array = (_Input * len(events))(*events)
        if ctypes.windll.user32.SendInput(len(events), array, ctypes.sizeof(_Input)) != len(events):
            raise RuntimeError("Windows blocked the input (is an administrator window in front?)")

    @staticmethod
    def _mouse(flags: int, dx: int = 0, dy: int = 0, data: int = 0) -> _Input:
        return _Input(0, _Union(mouse=_Mouse(dx, dy, data & 0xFFFFFFFF, flags, 0, 0)))

    @staticmethod
    def _key(vk: int, scan: int, flags: int) -> _Input:
        return _Input(1, _Union(key=_Key(vk, scan, flags, 0, 0)))

    def _move(self, x: int, y: int) -> _Input:
        w, h = self._size  # absolute coordinates run 0..65535; aim at the pixel's middle
        return self._mouse(0x8001, (x * 65536 + 32768) // w, (y * 65536 + 32768) // h)

    def move(self, x: int, y: int) -> None:
        self._send([self._move(x, y)])

    def click(self, x: int, y: int, count: int) -> None:
        # One SendInput call, so real mouse movement cannot land in between.
        self._send([self._move(x, y)] + [self._mouse(0x0002), self._mouse(0x0004)] * count)

    def scroll(self, dy: int) -> None:
        self._send([self._mouse(0x0800, data=max(-20, min(20, dy)) * 120)])

    def type_text(self, text: str) -> None:
        raw = text.encode("utf-16-le")
        units = [int.from_bytes(raw[i:i + 2], "little") for i in range(0, len(raw), 2)]
        self._send([self._key(0, u, f) for u in units for f in (0x0004, 0x0006)])

    def key(self, key: str) -> None:
        codes = key_codes(key)
        ext = lambda c: 0x0001 if c in EXTENDED else 0
        self._send([self._key(c, 0, ext(c)) for c in codes]
                   + [self._key(c, 0, ext(c) | 0x0002) for c in reversed(codes)])


class Hotkeys:
    """Global hotkeys. Callbacks run on this object's own thread."""

    MODS = {"alt": 1, "ctrl": 2, "shift": 4}

    def __init__(self, bindings: dict[str, Callable[[], None]]) -> None:
        self._bindings = list(bindings.items())
        self._ready, self._error = threading.Event(), ""
        self._thread = threading.Thread(target=self._run, daemon=True, name="hotkeys")
        self._thread.start()
        self._ready.wait()
        if self._error:
            raise RuntimeError(self._error)

    def _run(self) -> None:
        user32 = ctypes.windll.user32
        self._tid = ctypes.windll.kernel32.GetCurrentThreadId()
        registered = []
        for i, (combo, _) in enumerate(self._bindings):
            *mods, main = combo.split("+")
            flags = 0x4000 | sum(self.MODS[m] for m in mods)  # 0x4000: no auto-repeat
            if not user32.RegisterHotKey(None, i, flags, key_codes(main)[0]):
                self._error = f"hotkey {combo} is already used by another program"
                break
            registered.append(i)
        msg = wintypes.MSG()
        user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)  # creates the message queue
        self._ready.set()
        if not self._error:
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == 0x0312 and msg.wParam < len(self._bindings):
                    self._bindings[msg.wParam][1]()
        for i in registered:
            user32.UnregisterHotKey(None, i)

    def close(self) -> None:
        ctypes.windll.user32.PostThreadMessageW(self._tid, 0x0012, 0, 0)
        self._thread.join(2)
