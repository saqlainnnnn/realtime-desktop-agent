import asyncio

import cv2
import numpy as np
import pytest

from rtagent.agent import Approval
from rtagent.commands import parse_command
from rtagent.observe import ChangeDetector, ObserveConfig, Observer
from rtagent.state import AgentState
from rtagent.win import key_codes
from test_loops import World
from test_units import FRAME, screen


def desktop(clock="12:05", caret=False, popup=False):
    img = np.full((1080, 1920, 3), 245, np.uint8)
    cv2.putText(img, clock, (1820, 1065), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40,) * 3, 1)
    if caret:
        img[500:520, 700:702] = 0
    if popup:
        cv2.rectangle(img, (700, 400), (1200, 700), (255, 255, 255), -1)
        cv2.rectangle(img, (720, 640), (870, 686), (168, 95, 47), -1)
    return img


def test_caret_and_clock_are_ignored_but_a_popup_is_not():
    d = ChangeDetector(ObserveConfig())
    assert d.changed(desktop())
    assert not d.changed(desktop(caret=True))
    assert not d.changed(desktop(clock="12:06"))
    assert not d.changed(desktop(clock="23:48", caret=True))
    assert d.changed(desktop(popup=True))


def test_small_result_of_our_own_action_counts():
    d, img = ChangeDetector(ObserveConfig()), desktop()
    d.changed(img)
    ticked = img.copy()
    ticked[300:314, 300:314] = 0  # a checkbox
    assert not d.changed(ticked) and d.changed(ticked, sensitive=True)


def test_observer_publishes_only_changes():
    async def go():
        s, w = AgentState(), World(screen((300, 300, "Save")))
        task = asyncio.create_task(Observer(s, w.capture, ObserveConfig(fps=200)).run())
        await asyncio.sleep(0.15)
        assert s.frame_seq == 1 and w.n > 3
        w.img = screen((500, 300, "Save"))
        await asyncio.sleep(0.1)
        assert s.frame_seq == 2
        s.kill()
        await asyncio.wait_for(task, 1)
    asyncio.run(go())


def test_approval_ignores_presses_made_before_the_question():
    async def go():
        a = Approval()
        a.answer(True)
        c = parse_command('{"action":"click","x":1,"y":1,"label":"Delete"}', FRAME, 1, 1)
        ask = asyncio.create_task(a(c))
        await asyncio.sleep(0.01)
        assert not ask.done()
        a.answer(False)
        assert await ask is False
    asyncio.run(go())


def test_key_names():
    assert key_codes("ctrl+a") == [0x11, 0x41] and key_codes("f8") == [0x77]
    with pytest.raises(ValueError):
        key_codes("launch")
