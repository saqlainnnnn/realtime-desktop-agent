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
