import asyncio
import json
import time

import cv2
import numpy as np
import pytest

from rtagent.commands import Frame, InvalidCommand, JsonlBuffer, parse_command
from rtagent.infer import RateLimiter
from rtagent.staleness import check_target
from rtagent.state import AgentState


def screen(*buttons):
    img = np.full((600, 800, 3), 240, np.uint8)
    for x, y, label in buttons:
        cv2.rectangle(img, (x - 45, y - 16), (x + 45, y + 16), (180, 90, 30), -1)
        cv2.putText(img, label, (x - 35, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,) * 3, 2)
    return img


FRAME = Frame(1, 0.0, screen())


def parse(**obj):
    return parse_command(json.dumps(obj), FRAME, 1, 1)


def test_unchanged_target_is_ok_even_if_the_rest_of_the_screen_changed():
    a, b = screen((300, 300, "Save")), screen((300, 300, "Save"), (600, 100, "Other"))
    r = check_target(a, b, 300, 300)
    assert (r.status, r.x, r.y) == ("ok", 300, 300)


@pytest.mark.parametrize("dx,dy", [(60, 0), (-35, 80), (3, -2)])
def test_moved_target_is_found(dx, dy):
    r = check_target(screen((300, 300, "Save")), screen((300 + dx, 300 + dy, "Save")), 300, 300)
    assert (r.status, r.x, r.y) == ("moved", 300 + dx, 300 + dy)


def test_target_at_screen_edge_is_found():
    r = check_target(screen((10, 10, "Save")), screen((40, 50, "Save")), 10, 10)
    assert (r.status, r.x, r.y) == ("moved", 40, 50)


@pytest.mark.parametrize("after,why", [
    (screen(), "removed"),
    (screen((300, 300, "Drop")), "relabelled in place"),
    (screen((700, 300, "Save")), "beyond search radius"),
    (screen((400, 300, "Save"), (200, 300, "Save")), "two identical candidates"),
    (np.zeros((300, 400, 3), np.uint8), "resolution changed"),
])
def test_unsafe_targets_are_lost(after, why):
    assert check_target(screen((300, 300, "Save")), after, 300, 300).status == "lost", why


def test_popup_covering_target_is_lost():
    after = screen((300, 300, "Save"))
    cv2.rectangle(after, (150, 150), (650, 450), (255, 255, 255), -1)
    cv2.putText(after, "Subscribe!", (200, 300), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,) * 3, 2)
    assert check_target(screen((300, 300, "Save")), after, 300, 300).status == "lost"


def test_moved_button_that_was_greyed_out_is_lost():
    after = screen((360, 300, "Save"))
    greyed = (after * 0.4 + 140).astype(np.uint8)  # same shape, lower contrast
    assert check_target(screen((300, 300, "Save")), greyed, 300, 300).status == "lost"


def test_caret_blink_is_tolerated():
    after = screen((300, 300, "Save"))
    after[292:308, 310] = 0
    assert check_target(screen((300, 300, "Save")), after, 300, 300).status == "ok"


def test_jsonl_lines_complete_on_newline_only():
    b = JsonlBuffer()
    assert b.feed('```json\n{"a":') == []
    assert b.feed(' 1}\n{"b"') == ['{"a": 1}']
    assert b.feed(": 2}") == []
    assert b.close() == ['{"b": 2}']


@pytest.mark.parametrize("obj", [
    {"action": "rm"}, {"action": "click", "x": 1, "y": 1}, {"x": 1},
    {"action": "click", "x": 9999, "y": 1, "label": "a"},
    {"action": "click", "x": True, "y": 1, "label": "a"},
    {"action": "click", "x": float("nan"), "y": 1, "label": "a"},
    {"action": "type", "text": "hi\n"}, {"action": "key", "key": "enter"},
])
def test_invalid_commands_are_rejected(obj):
    with pytest.raises(InvalidCommand):
        parse(**obj)


def test_destructive_classification():
    assert parse(action="click", x=1, y=1, label="Send message").destructive
    assert parse(action="click", x=1, y=1, label="OK", destructive=True).destructive
    assert parse(action="key", key="Enter", label="Pay now").destructive
    assert parse(action="key", key="delete", label="cell").destructive
    assert not parse(action="click", x=1, y=1, label="Next").destructive
    assert not parse(action="key", key="enter", label="search box").destructive


def test_frame_slot_keeps_only_the_latest():
    s = AgentState()
    for i in range(30):
        s.put_frame(Frame(i, 0.0, FRAME.image))
    assert s.take_frame().id == 29 and s.frames_replaced == 29


def test_only_changed_words_bump_the_version():
    s = AgentState()
    s.set_instruction("click save", False)
    s.set_instruction("Click save.", True)
    assert (s.intent_version, s.intent_final) == (1, True)
    s.set_instruction("click cancel", False)
    assert (s.intent_version, s.intent_final) == (2, False)
    s.set_instruction("click cancel", True)
    s.set_instruction("click cancel", True)  # said again: a new request
    assert s.intent_version == 3


def test_rate_limiter_blocks_until_the_window_frees():
    async def go():
        r = RateLimiter(2, window_s=0.1)
        t = time.perf_counter()
        for _ in range(3):
            await r.acquire()
        return time.perf_counter() - t
    assert 0.045 <= asyncio.run(go()) < 0.09  # refills steadily, not all at once


def test_a_refusal_sets_the_wait_the_provider_asked_for():
    async def go():
        r = RateLimiter(2.8)
        for _ in range(2):
            await r.acquire()
        r.refused(5.8)
        return r.delay()
    assert 5.7 < asyncio.run(go()) <= 5.8


def test_a_moved_button_redrawn_at_a_fraction_of_a_pixel_is_still_the_same():
    def at(x, label="Start"):
        """Drawn large, then shrunk, as display scaling does."""
        img = np.full((2400, 3200, 3), 240, np.uint8)
        cv2.rectangle(img, (x - 180, 1136), (x + 180, 1264), (180, 90, 30), -1)
        cv2.putText(img, label, (x - 140, 1224), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (255,) * 3, 6)
        return cv2.resize(img, (800, 600), interpolation=cv2.INTER_AREA)
    for shift in (81, 82, 83, 84):
        r = check_target(at(1200), at(1200 + shift), 300, 300)
        assert r.status == "moved" and abs(r.x - 300 - shift / 4) <= 1
        assert check_target(at(1200), at(1200 + shift, "Stop"), 300, 300).status == "lost"


def test_same_label_in_another_colour_is_not_the_same_button():
    def at(x, colour):
        img = np.full((600, 800, 3), 240, np.uint8)
        cv2.rectangle(img, (x - 45, 284), (x + 45, 316), colour, -1)
        cv2.putText(img, "Go", (x - 15, 306), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,) * 3, 2)
        return img
    # Two colours with the same grey value, so only the colour check can tell them apart.
    blue, red = (180, 90, 30), (0, 90, 99)
    assert abs(int(cv2.cvtColor(np.uint8([[blue]]), cv2.COLOR_BGR2GRAY)[0, 0])
               - int(cv2.cvtColor(np.uint8([[red]]), cv2.COLOR_BGR2GRAY)[0, 0])) <= 2
    assert check_target(at(300, blue), at(340, blue), 300, 300).status == "moved"
    assert check_target(at(300, blue), at(340, red), 300, 300).status == "lost"


def test_find_chrome_uses_env_override_and_standard_dirs(monkeypatch, tmp_path):
    from rtagent.testpage import find_chrome

    custom = tmp_path / "custom-chrome.exe"
    custom.write_bytes(b"")
    monkeypatch.setenv("RTAGENT_CHROME", str(custom))
    assert find_chrome() == str(custom)

    monkeypatch.setenv("RTAGENT_CHROME", str(tmp_path / "missing.exe"))
    with pytest.raises(FileNotFoundError):
        find_chrome()

    monkeypatch.delenv("RTAGENT_CHROME", raising=False)
    monkeypatch.setenv("PROGRAMFILES", str(tmp_path / "pf"))
    monkeypatch.setenv("PROGRAMFILES(X86)", str(tmp_path / "pf86"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setattr("shutil.which", lambda _: None)
    with pytest.raises(FileNotFoundError):
        find_chrome()

    chrome = tmp_path / "local" / "Google" / "Chrome" / "Application" / "chrome.exe"
    chrome.parent.mkdir(parents=True)
    chrome.write_bytes(b"")
    assert find_chrome() == str(chrome)


def test_check_covered_recovers_taskbar_and_catches_real_windows():
    from rtagent.testpage import check_covered

    raised = []
    # Taskbar disappears after raise_front(): clean for both strict and demo modes.
    state = {"taskbar": True}

    def probe_recoverable(x, y):
        if state["taskbar"] and y > 1000:
            return 99, "Shell_TrayWnd"
        return 1, ""

    def raise_ok():
        raised.append(1)
        state["taskbar"] = False

    assert check_covered(1, 1920, 1080, probe_recoverable, raise_ok, ignore_taskbar=False) == ""
    assert len(raised) == 1

    # Persistent taskbar: strict mode flags it, demo mode ignores it.
    probe_stuck_bar = lambda x, y: (99, "Shell_TrayWnd") if y > 1000 else (1, "")
    assert "Shell_TrayWnd" in check_covered(1, 1920, 1080, probe_stuck_bar, lambda: None, ignore_taskbar=False)
    assert check_covered(1, 1920, 1080, probe_stuck_bar, lambda: None, ignore_taskbar=True) == ""

    # A real window still triggers even when taskbar is ignored.
    probe_real = lambda x, y: (99, "Shell_TrayWnd") if y > 1000 else ((77, "Notepad") if x < 100 else (1, ""))
    assert "Notepad" in check_covered(1, 1920, 1080, probe_real, lambda: None, ignore_taskbar=True)


def test_demo_cli_defaults():
    from rtagent.demo import build_parser, make_popup_trigger

    default = build_parser().parse_args(["static"])
    assert default.captions is True and default.beep is False and default.calls_per_min is None and default.early_calls is None
    custom = build_parser().parse_args(["popup", "--no-captions", "--beep", "--calls-per-min", "30", "--early-calls", "--popup-delay", "0.15"])
    assert (custom.page, custom.captions, custom.beep, custom.calls_per_min, custom.early_calls, custom.popup_delay) == (
        "popup", False, True, 30.0, True, 0.15)

    scheduled = []
    trigger = make_popup_trigger(lambda: scheduled.append("fired"), 0.08, schedule=lambda d, fn: scheduled.append(d) or fn())
    trigger({"event": "intent"})
    assert scheduled == []
    trigger({"event": "call_start"})
    trigger({"event": "call_start"})  # fires only once
    assert scheduled == [0.08, "fired"]


def test_fast_moving_target_is_relocated_up_to_280_px():
    r = check_target(screen((200, 300, "Start")), screen((480, 300, "Start")), 200, 300)
    assert (r.status, r.x, r.y) == ("moved", 480, 300)


def test_uia_filter_clips_and_drops_tiny_or_full_window_boxes():
    from rtagent.uia import filter_uia_boxes

    raw = [
        (-10, 20, 80, 60),       # clipped to (0, 20, 80, 60)
        (10, 10, 15, 15),        # too tiny
        (0, 0, 1900, 1050),      # whole window container
        (100, 200, 260, 244),    # valid button
    ]
    assert filter_uia_boxes(raw, 1920, 1080) == [(0, 20, 80, 60), (100, 200, 260, 244)]


def test_hybrid_marks_prioritise_leaf_uia_controls_and_avoid_overlapping_tags():
    from rtagent.marks import Mark, _intersects, find_marks, place_tag

    img = np.full((600, 800, 3), 240, np.uint8)
    # Add plain non-clickable body text on the screen: rich UIA should suppress noisy text blobs.
    for i in range(6):
        cv2.putText(img, f"Paragraph line number {i}", (40, 320 + i * 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1)
    # Also draw one custom-painted button not exposed by UIA.
    cv2.rectangle(img, (500, 420), (640, 464), (180, 90, 30), -1)

    uia = [
        (40, 100, 240, 140),     # enclosing row
        (50, 105, 110, 135),     # leaf button 1 inside row
        (115, 105, 175, 135),    # leaf button 2 right next to it
        (180, 105, 235, 135),    # leaf button 3
        (245, 105, 305, 135),    # leaf button 4
    ]
    marks = find_marks(img, uia_boxes=uia)
    centers = [m.center for m in marks]
    # All 4 leaf buttons kept, custom pixel button supplemented, body paragraphs ignored.
    assert (80, 120) in centers and (145, 120) in centers and (207, 120) in centers
    assert any(500 <= cx <= 640 and 420 <= cy <= 464 for cx, cy in centers)
    assert not any(cy >= 310 and cx < 400 for cx, cy in centers)

    # Tightly packed toolbar marks get non-overlapping tags.
    placed = []
    toolbar = [Mark(i + 1, 60 + i * 44, 100, 100 + i * 44, 132) for i in range(5)]
    for m in toolbar:
        box = place_tag(m, 26, 22, 800, 600, placed)
        assert all(_intersects(box, prev) == 0 for prev in placed)
        placed.append(box)
