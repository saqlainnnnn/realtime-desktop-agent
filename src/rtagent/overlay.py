"""Two click-through windows for the person watching.

Captions: what the agent heard and what it is doing. Their area is blanked in the
agent's own screenshots, so the model never reads them, but screen recorders do.
WaitTimer: counts down while the free tier makes us wait. Left out of every capture."""
from __future__ import annotations

import ctypes
import gc
import math
import queue
import threading
import time

WHITE, GREY, GREEN, AMBER, RED = "#ffffff", "#a8b0bb", "#4ade80", "#fbbf24", "#f87171"


class CaptionText:
    """Turns agent events into (heard, heard colour, status, status colour)."""

    def __init__(self) -> None:
        self.view = ("", GREY, "Starting", GREY)
        self._stopped_at: float | None = None

    def update(self, e: dict) -> bool:
        heard, heard_color, status, color = self.view
        kind = e["event"]
        if kind == "listening":
            status, color = "Listening", GREEN
        elif kind == "speech_start":
            status, color = "Hearing you", GREEN
        elif kind == "speech_end":
            self._stopped_at = e["stopped_at"]
        elif kind == "intent":
            heard, heard_color = e["text"], WHITE if e["final"] else GREY
            if e["final"]:
                status, color = "Thinking", AMBER
        elif kind == "incomplete":
            status, color = "Not a full instruction yet. Keep going.", AMBER
        elif kind == "waiting_for_quota":
            status, color = f"Waiting {e['seconds']:.0f} s for the free tier's limit", AMBER
        elif kind == "confirm":
            status, color = f"{e['label']}?   F8 = yes   F9 = no", RED
        elif kind == "target_lost":
            status, color = "Target covered or changed — looking again", AMBER
        elif kind == "act":
            took = f"   {e['t'] - self._stopped_at:.2f} s after you stopped" if self._stopped_at else ""
            moved = " (relocated)" if e.get("moved") else ""
            status, color = f"{e['action'].replace('_', ' ').capitalize()} {e.get('label', '')}{moved}{took}", GREEN
            self._stopped_at = None  # later steps are not a reaction time
        elif kind == "outcome" and e["outcome"] == "denied":
            status, color = "Not done: you said no", AMBER
        elif kind == "done_nothing":
            status, color = "Nothing on screen matches that", AMBER
        elif kind == "gave_up":
            status, color = "The target keeps changing, so I stopped", AMBER
        elif kind == "call_error":
            status, color = "The model did not answer", RED
        elif kind == "cancelled":
            heard, status, color = "", "Cancelled", AMBER
        elif kind == "killed":
            status, color = "Stopped", RED
        new = (heard, heard_color, status, color)
        changed, self.view = new != self.view, new
        return changed


def click_through(root) -> ctypes.c_void_p:
    """Makes a tkinter window ignore the mouse and never take the focus."""
    user32 = ctypes.windll.user32
    user32.GetParent.restype = ctypes.c_void_p
    hwnd = ctypes.c_void_p(user32.GetParent(root.winfo_id()) or root.winfo_id())
    style = user32.GetWindowLongW(hwnd, -20)
    # Layered + transparent: clicks fall through. No-activate: never takes the focus.
    user32.SetWindowLongW(hwnd, -20, style | 0x80000 | 0x20 | 0x08000000 | 0x80)
    return hwnd


class WaitTimer:
    """Shows itself only during a wait."""
    WIDTH, HEIGHT = 560, 64

    def __init__(self) -> None:
        from .win import make_dpi_aware
        make_dpi_aware()
        self._until, self._closing = 0.0, False
        self.hidden_from_capture = False
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="timer")
        self._thread.start()
        self._ready.wait(5)

    def start(self, seconds: float) -> None:
        self._until = time.perf_counter() + seconds

    def stop(self) -> None:
        self._until = 0.0

    def event(self, e: dict) -> None:
        if e["event"] == "waiting_for_quota":
            self.start(e["seconds"])
        elif e["event"] in {"call_start", "killed"}:
            self.stop()

    def close(self) -> None:
        self._closing = True
        self._thread.join(3)

    def _run(self) -> None:  # tkinter must live entirely on one thread
        import tkinter
        user32 = ctypes.windll.user32
        x = (user32.GetSystemMetrics(0) - self.WIDTH) // 2
        root = tkinter.Tk()
        root.overrideredirect(True)
        root.attributes("-topmost", True, "-alpha", 0.94)
        root.configure(bg="#111827")
        root.geometry(f"{self.WIDTH}x{self.HEIGHT}+{x}+-500")
        label = tkinter.Label(root, bg="#111827", fg=AMBER, font=("Segoe UI Semibold", -24))
        label.place(x=0, y=0, relwidth=1, relheight=1)
        root.update()
        hwnd = click_through(root)
        # WDA_EXCLUDEFROMCAPTURE. If Windows refuses, never show it: the model would see it.
        self.hidden_from_capture = bool(user32.SetWindowDisplayAffinity(hwnd, 0x11))

        def tick() -> None:
            if self._closing:
                root.destroy()
                return
            left = self._until - time.perf_counter()
            showing = left > 0 and self.hidden_from_capture
            if showing:
                label.config(text=wait_text(left))
            user32.SetWindowPos(hwnd, ctypes.c_void_p(-1), x, 24 if showing else -500, 0, 0, 0x0001 | 0x0010)
            root.after(100, tick)
        tick()
        self._ready.set()
        root.mainloop()
        root = label = None  # free tkinter here, not later on another thread
        gc.collect()


def wait_text(left: float) -> str:
    seconds = math.ceil(left)
    if seconds > 90:
        return f"Groq's daily free limit is used up. Next call in {math.ceil(seconds / 60)} min"
    return f"Waiting for Groq's free limit: {seconds} s"


class Captions:
    WIDTH, HEIGHT = 1000, 96

    def __init__(self) -> None:
        from .win import make_dpi_aware
        make_dpi_aware()
        user32 = ctypes.windll.user32
        w, h = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
        x, y = (w - self.WIDTH) // 2, int(h * 0.84)
        self.rect = (x, y, x + self.WIDTH, y + self.HEIGHT)
        self._text, self._views = CaptionText(), queue.Queue()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="captions")
        self._thread.start()
        self._ready.wait(5)

    def event(self, e: dict) -> None:
        if self._text.update(e):
            self._views.put(self._text.view)

    def close(self) -> None:
        self._views.put(None)
        self._thread.join(3)

    def _run(self) -> None:  # tkinter must live entirely on one thread
        import tkinter
        root = tkinter.Tk()
        root.overrideredirect(True)
        root.attributes("-topmost", True, "-alpha", 0.94)
        root.configure(bg="#111827")
        root.geometry(f"{self.WIDTH}x{self.HEIGHT}+{self.rect[0]}+{self.rect[1]}")
        heard = tkinter.Label(root, bg="#111827", font=("Segoe UI", -28), anchor="w")
        status = tkinter.Label(root, bg="#111827", font=("Segoe UI Semibold", -20), anchor="w")
        heard.place(x=24, y=8, width=self.WIDTH - 48, height=44)
        status.place(x=24, y=54, width=self.WIDTH - 48, height=32)
        root.update()
        user32, hwnd = ctypes.windll.user32, click_through(root)

        def show(view) -> None:
            text = view[0] if len(view[0]) <= 68 else "..." + view[0][-65:]
            heard.config(text=f'"{text}"' if text else "", fg=view[1])
            status.config(text=view[2], fg=view[3])

        def tick() -> None:
            view = False
            while not self._views.empty():
                view = self._views.get()
                if view is None:
                    root.destroy()
                    return
            if view:
                show(view)
            user32.SetWindowPos(hwnd, ctypes.c_void_p(-1), 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0010)
            root.after(30, tick)
        show(self._text.view)
        tick()
        self._ready.set()
        root.mainloop()
        root = heard = status = None  # free tkinter here, not later on another thread
        gc.collect()


def flash_spec(e: dict) -> tuple[int, int, str, str] | None:
    """Visual ring (x, y, colour, tag) for an action event, or None."""
    if e.get("event") != "act" or e.get("x") is None or e.get("y") is None:
        return None
    moved = bool(e.get("moved"))
    return int(e["x"]), int(e["y"]), AMBER if moved else GREEN, "RELOCATED" if moved else ""


class TargetFlash:
    """Brief click-through ring around each click/type so viewers see targets and relocations.
    Hides immediately on call_start so it never appears in the next screenshot."""
    SIZE = 104
    DURATION_S = 0.42
    CHROMA = "#010203"

    def __init__(self) -> None:
        from .win import make_dpi_aware
        make_dpi_aware()
        self._queue: queue.Queue[tuple[int, int, str, str] | str | None] = queue.Queue()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="flash")
        self._thread.start()
        self._ready.wait(5)

    def event(self, e: dict) -> None:
        if spec := flash_spec(e):
            self._queue.put(spec)
        elif e.get("event") in {"call_start", "killed"}:
            self._queue.put("hide")

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(3)

    def _run(self) -> None:  # tkinter must live entirely on one thread
        import tkinter
        root = tkinter.Tk()
        root.overrideredirect(True)
        root.attributes("-topmost", True, "-transparentcolor", self.CHROMA)
        root.configure(bg=self.CHROMA)
        root.geometry(f"{self.SIZE}x{self.SIZE}+-500+-500")
        canvas = tkinter.Canvas(root, width=self.SIZE, height=self.SIZE, bg=self.CHROMA, highlightthickness=0)
        canvas.pack()
        ring = canvas.create_oval(22, 22, self.SIZE - 22, self.SIZE - 22, outline=GREEN, width=4)
        dot = canvas.create_oval(self.SIZE // 2 - 4, self.SIZE // 2 - 4, self.SIZE // 2 + 4, self.SIZE // 2 + 4,
                                 fill=GREEN, outline="")
        tag = canvas.create_text(self.SIZE // 2, 11, text="", fill=AMBER, font=("Segoe UI Semibold", -12))
        root.update()
        user32, hwnd = ctypes.windll.user32, click_through(root)
        until = 0.0

        def hide() -> None:
            user32.SetWindowPos(hwnd, ctypes.c_void_p(-1), -500, -500, 0, 0, 0x0001 | 0x0010)

        def tick() -> None:
            nonlocal until
            while not self._queue.empty():
                item = self._queue.get()
                if item is None:
                    root.destroy()
                    return
                if item == "hide":
                    until = 0.0
                    hide()
                else:
                    x, y, color, label = item
                    canvas.itemconfig(ring, outline=color)
                    canvas.itemconfig(dot, fill=color)
                    canvas.itemconfig(tag, text=label, fill=color)
                    user32.SetWindowPos(hwnd, ctypes.c_void_p(-1), x - self.SIZE // 2, y - self.SIZE // 2,
                                        0, 0, 0x0001 | 0x0010)
                    until = time.perf_counter() + self.DURATION_S
            if until and time.perf_counter() >= until:
                until = 0.0
                hide()
            root.after(25, tick)
        tick()
        self._ready.set()
        root.mainloop()
        root = canvas = None
        gc.collect()


def plain(e: dict) -> str:
    """One line for the terminal, or "" for events that need no mention.
    Half-heard text is left out: it looked like repeated instructions."""
    kind = e["event"]
    if kind == "intent":
        return f'heard: "{e["text"]}"' if e["final"] else ""
    if kind == "call_start":
        return "asking the model"
    if kind == "act":
        return f'{e["action"]} {e.get("label", "")}'
    if kind == "outcome" and e["outcome"] in {"stale_target", "denied", "error", "interrupted"}:
        return f'{e["action"]} {e["label"]}: {e["outcome"]}'
    return {
        "incomplete": "waiting for the rest of the sentence",
        "waiting_for_quota": f'waiting {e.get("seconds")} s for the free limit',
        "confirm": f'{e.get("label")}? F8 = yes, F9 = no',
        "done_nothing": "nothing on screen matches that",
        "repeat_ignored": f'already did that, not repeating {e.get("label")}',
        "gave_up": "the target keeps changing, giving up",
        "cancelled": "cancelled",
        "wrong_screen": f'the test page is covered by {e.get("covered_by")}, stopping',
        "call_error": "" if "HTTP 429" in e.get("error", "") else f'the model failed: {e.get("error")}',
        "invalid_command": f'ignored a bad reply: {e.get("error")}',
        "killed": "stopped",
    }.get(kind, "")
