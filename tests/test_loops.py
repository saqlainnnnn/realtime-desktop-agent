"""Staleness and cancellation, end to end with the mock model."""
import asyncio
import json
from contextlib import asynccontextmanager

import numpy as np

from rtagent.commands import Frame
from rtagent.execute import Executor
from rtagent.infer import InferConfig, InferLoop, RateLimiter
from rtagent.provider import MockProvider
from rtagent.state import AgentState
from test_units import screen


def line(action, **kw):
    return json.dumps({"action": action, **kw})


def click(label="Save", x=300, y=300):
    return line("click", x=x, y=y, label=label)


DONE = line("done")


class World:
    """A fake screen, mouse and keyboard."""

    def __init__(self, img):
        self.img, self.n, self.actions, self.on_type = img, 0, [], None

    def frame(self):
        self.n += 1
        return Frame(self.n, 0.0, self.img)

    async def capture(self):
        return self.frame()

    def move(self, x, y): self.actions.append(("move", x, y))
    def click(self, x, y, count): self.actions.append(("click", x, y))
    def scroll(self, dy): self.actions.append(("scroll", dy))
    def key(self, key): self.actions.append(("key", key))

    def type_text(self, text):
        self.actions.append(("type", text))
        if self.on_type:
            self.on_type()


async def refuse(_):
    return False


@asynccontextmanager
async def agent(script, *, confirm=refuse, dry_run=False, cfg=None, limiter=None, **mock):
    state, world = AgentState(), World(screen((300, 300, "Save")))
    model = MockProvider(script, **mock)
    cfg = cfg or InferConfig(calls_per_min=1000, partial_debounce_s=0.0, settle_s=0.0,
                             retry_base_s=0.0)
    loops = [InferLoop(state, model, cfg, limiter),
             Executor(state, world, world.capture, confirm, dry_run)]
    tasks = [asyncio.create_task(x.run()) for x in loops]
    state.put_frame(world.frame())
    try:
        yield state, world, model
        for t in tasks:
            assert not t.done() or t.exception() is None
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def outcomes(state):
    return [e["outcome"] for e in state.events if e["event"] == "outcome"]


async def until(pred):
    async with asyncio.timeout(3):
        while not pred():
            await asyncio.sleep(0.002)


def run(coro):
    asyncio.run(coro)


def test_first_command_runs_before_the_stream_ends():
    async def go():
        async with agent(lambda r: [click()] + [line("scroll", dy=1)] * 50,
                         chunk_s=0.01) as (s, w, m):
            s.set_instruction("click save", True)
            await until(lambda: w.actions)
            assert w.actions[0] == ("click", 300, 300) and not m.completed
    run(go())


def test_new_intent_cancels_stream_and_flushes_queue():
    async def go():
        def script(r):
            return [click()] * 20 if "save" in r.instruction else [line("scroll", dy=7), DONE]
        async with agent(script, chunk_s=0.002) as (s, w, m):
            s.set_instruction("click save", False)  # partial, so the clicks are held
            await until(lambda: len(s.queue) >= 2)
            s.set_instruction("scroll down", True)
            assert not s.queue
            await until(lambda: "done" in outcomes(s))
            assert w.actions == [("scroll", 7)]
            assert m.aborted == [1] and "stale_intent" in outcomes(s)
    run(go())


def test_partial_speech_allows_only_reversible_actions():
    async def go():
        async with agent(lambda r: [line("move", x=300, y=300), click(), DONE]) as (s, w, m):
            s.set_instruction("click save", False)
            await until(lambda: w.actions)
            await asyncio.sleep(0.05)
            assert w.actions == [("move", 300, 300)]
            s.set_instruction("Click save.", True)
            await until(lambda: "done" in outcomes(s))
            assert w.actions[1:] == [("click", 300, 300)]
            assert len(m.requests) == 1  # speculative call was reused
    run(go())


def test_moved_button_is_clicked_where_it_is_now():
    async def go():
        async with agent(lambda r: [click(), DONE], first_token_s=0.05) as (s, w, m):
            s.set_instruction("click save", True)
            await until(lambda: m.requests)
            w.img = screen((360, 330, "Save"))
            await until(lambda: "done" in outcomes(s))
            assert w.actions == [("click", 360, 330)] and "relocated" in outcomes(s)
    run(go())


def test_lost_target_drops_the_rest_of_the_plan_and_reinfers():
    async def go():
        def script(r):
            if r.call_id == 1:
                return [click(), line("type", text="wrong place")]
            return [click("Close", 500, 200), DONE]
        async with agent(script, first_token_s=0.03) as (s, w, m):
            s.set_instruction("click save", True)
            await until(lambda: m.requests)
            w.img = screen((500, 200, "Close"))
            await until(lambda: "done" in outcomes(s))
            assert w.actions == [("click", 500, 200)] and len(m.requests) == 2
            assert outcomes(s)[0] == "stale_target"
            assert '"Save"' in m.requests[1].note and s.lost_label == ""  # told why it must look again
    run(go())


def test_gives_up_on_a_target_that_never_stops_changing():
    async def go():
        async with agent(lambda r: [click(), DONE], first_token_s=0.01) as (s, w, m):
            noise, frame = np.random.default_rng(1), w.frame

            def video():
                w.img = noise.integers(0, 255, (600, 800, 3), np.uint8)
                return frame()
            w.frame = video
            s.set_instruction("click save", True)
            await until(lambda: "gave_up" in outcomes(s))
            await asyncio.sleep(0.05)
            assert len(m.requests) == 3 and w.actions == []
            w.frame, w.img = frame, screen((300, 300, "Save"))
            s.put_frame(w.frame())
            s.set_instruction("click save now", True)  # a new request starts afresh
            await until(lambda: "done" in outcomes(s))
            assert w.actions == [("click", 300, 300)]
    run(go())


def test_intent_change_during_capture_stops_the_click():
    async def go():
        async with agent(lambda r: [click()] if r.call_id == 1 else [DONE]) as (s, w, m):
            frame = w.frame

            def frame_while_user_speaks():
                s.set_instruction("never mind", True)
                return frame()
            w.frame = frame_while_user_speaks
            s.set_instruction("click save", True)
            await until(lambda: "done" in outcomes(s))
            assert w.actions == [] and outcomes(s)[0] == "stale_intent"
    run(go())


def test_destructive_needs_approval_and_denial_ends_the_task():
    async def go(approve):
        asked = []

        async def confirm(c):
            asked.append(c.label)
            return approve
        async with agent(lambda r: [click("Delete all"), DONE], confirm=confirm) as (s, w, m):
            s.set_instruction("delete it", True)
            await until(lambda: {"done", "denied"} & set(outcomes(s)))
            await asyncio.sleep(0.03)
            assert asked == ["Delete all"] and len(m.requests) == 1
            assert w.actions == ([("click", 300, 300)] if approve else [])
    run(go(True))
    run(go(False))


def test_screen_is_rechecked_after_confirmation():
    async def go():
        async with agent(lambda r: [click("Delete")] if r.call_id == 1 else [DONE],
                         confirm=lambda c: approve_late()) as (s, w, m):
            async def approve_late():
                w.img = screen()  # the button vanishes while the user decides
                return True
            s.set_instruction("delete it", True)
            await until(lambda: "done" in outcomes(s))
            assert w.actions == [] and outcomes(s)[0] == "stale_target"
    run(go())


def test_kill_during_confirmation_stops_everything():
    async def go():
        async def never(_):
            await asyncio.Event().wait()
        async with agent(lambda r: [click("Delete")], confirm=never) as (s, w, m):
            s.set_instruction("delete it", True)
            await until(lambda: s.executing)
            s.kill()
            await until(lambda: "killed" in outcomes(s))
            s.set_instruction("click save", True)
            await asyncio.sleep(0.03)
            assert w.actions == [] and len(m.requests) == 1
    run(go())


def test_kill_interrupts_typing():
    async def go():
        async with agent(lambda r: [line("type", text="x" * 80)]) as (s, w, m):
            w.on_type = s.kill
            s.set_instruction("type it", True)
            await until(lambda: outcomes(s))
            assert w.actions == [("type", "x" * 8)] and outcomes(s) == ["interrupted"]
    run(go())


def test_dry_run_never_touches_input():
    async def go():
        async with agent(lambda r: [click("Delete"), DONE], dry_run=True) as (s, w, m):
            s.set_instruction("delete it", True)
            await until(lambda: "done" in outcomes(s))
            assert w.actions == [] and outcomes(s)[0] == "dry_run"
    run(go())


def test_no_calls_while_idle_and_one_per_screen_change():
    async def go():
        async with agent(lambda r: [line("scroll", dy=1)]) as (s, w, m):
            await asyncio.sleep(0.03)
            assert not m.requests  # no instruction yet
            s.set_instruction("scroll", True)
            await until(lambda: w.actions)
            await asyncio.sleep(0.05)
            assert len(m.requests) == 1  # nothing changed
            s.put_frame(w.frame())
            await until(lambda: len(m.requests) == 2)
    run(go())


def test_thirty_frames_during_one_call_cause_one_more_call():
    async def go():
        async with agent(lambda r: [], first_token_s=0.05) as (s, w, m):
            s.set_instruction("watch", True)
            await until(lambda: m.requests)
            for _ in range(30):
                s.put_frame(w.frame())
            await asyncio.sleep(0.2)
            assert len(m.requests) == 2 and m.requests[1].frame.id == w.n
    run(go())


def test_rapid_partials_are_debounced_into_one_call():
    async def go():
        cfg = InferConfig(calls_per_min=1000, partial_debounce_s=0.05, settle_s=0.0)
        limiter = RateLimiter(1000)
        async with agent(lambda r: [line("scroll", dy=1), DONE], cfg=cfg, limiter=limiter) as (s, w, m):
            for text in ("click", "click the", "click the save"):
                s.set_instruction(text, False)
                await asyncio.sleep(0.005)
            s.set_instruction("click the save button", True)
            await until(lambda: "done" in outcomes(s))
            assert [r.instruction for r in m.requests] == ["click the save button"]
            assert limiter.started == 1  # superseded words used no quota
    run(go())


def test_done_lets_the_stream_finish_but_ignores_later_commands():
    async def go():
        async with agent(lambda r: [line("scroll", dy=1), DONE] + [line("scroll", dy=2)] * 5,
                         chunk_s=0.005) as (s, w, m):
            s.set_instruction("nothing to do", True)
            await until(lambda: m.completed)
            await asyncio.sleep(0.02)
            assert w.actions == [("scroll", 1)] and m.aborted == [] and len(m.requests) == 1
    run(go())


def test_done_without_doing_anything_is_questioned_once():
    async def go(second):
        async with agent(lambda r: [DONE] if r.call_id == 1 else second) as (s, w, m):
            s.set_instruction("click save", True)
            await until(lambda: "done" in outcomes(s))
            await asyncio.sleep(0.03)
            assert len(m.requests) == 2 and not m.requests[0].note and m.requests[1].note
            assert len(w.actions) == len(second) - 1
    run(go([click(), DONE]))
    run(go([DONE]))


def test_empty_done_on_partial_speech_waits_for_the_final_words():
    async def go():
        async with agent(lambda r: [click(), DONE] if r.final else [DONE]) as (s, w, m):
            s.set_instruction("click save", False)
            await asyncio.sleep(0.05)
            assert len(m.requests) == 1
            s.set_instruction("click save", True)
            await until(lambda: "done" in outcomes(s))
            assert w.actions == [("click", 300, 300)] and len(m.requests) == 2
    run(go())


def test_numbered_model_sees_marks_and_clicks_the_real_pixels():
    async def go():
        async with agent(lambda r: [line("click", mark=1, label="Save"), DONE]) as (s, w, m):
            m.numbered = True
            s.set_instruction("click save", True)
            await until(lambda: "done" in outcomes(s))
            (_, x, y), = w.actions
            assert abs(x - 300) < 4 and abs(y - 300) < 4
            r = m.requests[0]
            assert (r.image != r.frame.image).any()  # marks drawn on a copy only
            assert (r.frame.image == screen((300, 300, "Save"))).all()
    run(go())


def test_nothing_is_sent_or_clicked_when_the_wrong_window_is_in_front():
    async def go(covered_from_start):
        async with agent(lambda r: [click(), DONE], first_token_s=0.03) as (s, w, m):
            s.covered_by = lambda: "Popup" if covered_from_start or m.requests else ""
            s.set_instruction("click save", True)
            await until(lambda: s.killed)
            await asyncio.sleep(0.05)
            assert w.actions == [] and len(m.requests) == (0 if covered_from_start else 1)
            assert any(e["event"] == "wrong_screen" for e in s.events)
    run(go(True))
    run(go(False))


def test_does_not_click_the_same_button_again_when_done_is_missing():
    async def go():
        async with agent(lambda r: [click()]) as (s, w, m):
            s.set_instruction("click save", True)
            await until(lambda: w.actions)
            s.put_frame(w.frame())  # the click changed the screen
            await until(lambda: s.finished_version == s.intent_version)
            assert len(w.actions) == 1 and len(m.requests) == 2
            s.set_instruction("click save", True)  # asking again still works
            await until(lambda: len(w.actions) == 2)
    run(go())


def test_the_same_click_twice_in_one_reply_is_allowed():
    async def go():
        async with agent(lambda r: [click(), click(), DONE]) as (s, w, m):
            s.set_instruction("click save twice", True)
            await until(lambda: "done" in outcomes(s))
            assert len(w.actions) == 2
    run(go())


def test_provider_errors_retry_then_stop():
    async def go():
        def script(r):
            raise RuntimeError("503")
        async with agent(script) as (s, w, m):
            s.set_instruction("click save", True)
            await until(lambda: len(m.requests) == 4)
            await asyncio.sleep(0.05)
            assert len(m.requests) == 4 and w.actions == []
    run(go())


def test_frame_is_pre_annotated_and_encoded_before_instruction_arrives():
    async def go():
        encoded = []
        state, world = AgentState(), World(screen((300, 300, "Save")))
        model = MockProvider(lambda r: [line("click", mark=1, label="Save"), DONE])
        model.numbered = True
        model.encode_b64 = lambda img: encoded.append(img.shape) or "PREENCODED"
        cfg = InferConfig(calls_per_min=1000, partial_debounce_s=0.0, settle_s=0.0, retry_base_s=0.0)
        loops = [InferLoop(state, model, cfg), Executor(state, world, world.capture, refuse, False)]
        tasks = [asyncio.create_task(x.run()) for x in loops]
        try:
            state.put_frame(world.frame())
            await until(lambda: encoded)
            state.set_instruction("click save", True)
            await until(lambda: "done" in outcomes(state))
            assert model.requests[0].jpeg_b64 == "PREENCODED"
            marks_stage = next(e for e in state.events if e["event"] == "stage" and e["name"] == "marks")
            assert marks_stage["seconds"] == 0.0
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    run(go())


def test_type_waits_for_focus_and_aborts_if_superseded_during_settle():
    async def go():
        state, world = AgentState(), World(screen((300, 300, "Save")))
        model = MockProvider(lambda r: [line("type", x=300, y=300, text="hello", label="Name"), DONE])
        cfg = InferConfig(calls_per_min=1000, partial_debounce_s=0.0, settle_s=0.0)
        loops = [InferLoop(state, model, cfg),
                 Executor(state, world, world.capture, refuse, False, focus_settle_s=0.05)]
        tasks = [asyncio.create_task(x.run()) for x in loops]
        try:
            state.put_frame(world.frame())
            state.set_instruction("type hello", True)
            await until(lambda: world.actions == [("click", 300, 300)])
            state.cancel("changed mind")  # during the 50 ms focus settle window
            await until(lambda: "interrupted" in outcomes(state))
            assert world.actions == [("click", 300, 300)]  # never typed
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    run(go())


def test_infer_uses_uia_boxes_when_detector_is_provided():
    async def go():
        # Flat borderless image: pixel detector finds nothing, UIA detector supplies the button box.
        img = np.full((600, 800, 3), 240, np.uint8)
        state, world = AgentState(), World(img)
        model = MockProvider(lambda r: [line("click", mark=1, label="Calc 7"), DONE])
        model.numbered = True
        cfg = InferConfig(calls_per_min=1000, partial_debounce_s=0.0, settle_s=0.0)
        loops = [InferLoop(state, model, cfg, detect_boxes=lambda w, h: [(250, 200, 350, 260)]),
                 Executor(state, world, world.capture, refuse, False)]
        tasks = [asyncio.create_task(x.run()) for x in loops]
        try:
            state.put_frame(world.frame())
            state.set_instruction("click 7", True)
            await until(lambda: "done" in outcomes(state))
            assert world.actions == [("click", 300, 230)]
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    run(go())
