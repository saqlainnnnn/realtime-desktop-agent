"""The baseline, and how the benchmark scores and reports."""
import asyncio

from rtagent.baseline import run_baseline
from rtagent.bench import TASKS, cost, counts_for_speed, drive_baseline, judge, out_of_quota, plan, spread, stages, summary
from rtagent.cloud import ProviderError
from rtagent.infer import RateLimiter
from rtagent.provider import MockProvider
from rtagent.state import AgentState
from test_loops import DONE, World, click
from test_units import screen


def baseline(script, state=None, limiter=None, **mock):
    state, world = state or AgentState(), World(screen((300, 300, "Save")))
    model = MockProvider(script, **mock)
    asyncio.run(run_baseline(state, model, world, world.capture, "click save", limiter or RateLimiter(1000)))
    return state, world, model


def test_baseline_acts_only_after_the_whole_reply():
    state, world, model = baseline(lambda r: [click(), click("Two", 100, 100), DONE, click("Late", 5, 5)],
                                   chunk_s=0.001)
    assert world.actions == [("click", 300, 300), ("click", 100, 100)]
    kinds = [e["event"] for e in state.events]
    assert kinds.index("act") > kinds.index("call_end")
    assert len(model.requests) == 1


def test_baseline_never_checks_whether_the_screen_changed():
    state, world = AgentState(), World(screen((300, 300, "Save")))

    def reply(_):
        world.img = screen((600, 100, "Save"))
        return [click(), DONE]
    asyncio.run(run_baseline(state, MockProvider(reply), world, world.capture, "click save", RateLimiter(1000)))
    assert world.actions == [("click", 300, 300)]  # where it used to be


def test_baseline_obeys_the_kill_key_the_covered_page_and_risky_buttons():
    state = AgentState()
    state.kill()
    _, world, model = baseline(lambda r: [click()], state)
    assert world.actions == [] and model.requests == []
    state = AgentState()
    state.covered_by = lambda: "Popup"
    _, world, model = baseline(lambda r: [click()], state)
    assert world.actions == [] and model.requests == []
    _, world, _ = baseline(lambda r: [click("Delete"), DONE])
    assert world.actions == []


def test_a_refused_baseline_call_is_retried_like_the_agent():
    tries = []

    def refuse_once(_):
        tries.append(1)
        if len(tries) == 1:
            raise ProviderError(429, "slow down", "0.05")
        return [click(), DONE]
    state, world, _ = baseline(refuse_once)
    assert world.actions == [("click", 300, 300)]
    assert cost(state.events)["refused"] == 1 and not out_of_quota(state.events)


def test_the_daily_limit_ends_the_run_at_once():
    def refuse(_):
        raise ProviderError(429, "come back later", "691")
    state, world, model = baseline(refuse)
    assert world.actions == [] and len(model.requests) == 1 and out_of_quota(state.events)


def seen(*targets, form=None):
    return [{"target": t, "t": 10 + i, "form": form or {}} for i, t in enumerate(targets, 1)]


def score(name, clicks, inputs=(), popup_at=None):
    return judge(TASKS[name], clicks, list(inputs), popup_at, 10)


def test_the_page_decides_success_and_wrong_clicks():
    good = score("static", seen("Archive"))
    assert good["success"] and good["first_ms"] == good["task_ms"] == 1000
    late = score("static", seen("Export", "Archive"))
    assert not late["success"] and late["wrong_clicks"] == 1 and late["first_ms"] == 2000
    assert not score("static", seen("Archive", "Archive"))["success"]  # clicked twice
    missed = score("static", seen(""))  # empty space
    assert missed["wrong_clicks"] == 1 and missed["first_ms"] is None
    assert not score("static", [])["success"]
    assert not score("changed", seen("Blue", "Green"))["success"]


def test_the_form_counts_from_the_first_correct_letter_and_needs_every_field():
    right = {"name": "Asha", "email": "", "city": "Pune"}
    letters = [{"t": 10.4, "name": "email", "value": "A"}, {"t": 10.5, "name": "name", "value": "As"}]
    good = score("form", seen("field", "Save", form=right), letters)
    assert good["success"] and good["first_ms"] == 500 and good["task_ms"] == 2000
    assert not score("form", seen("Save", form={**right, "name": "AshaAsha"}), letters)["success"]
    assert not score("form", seen("Save", "Save", form=right), letters)["success"]


def test_the_popup_must_be_closed_only_if_it_came_first():
    assert score("popup", seen("Close", "Continue"), popup_at=10.5)["success"]
    assert not score("popup", seen("Subscribe", "Continue"), popup_at=10.5)["success"]
    assert not score("popup", seen(""), popup_at=10.5)["success"]
    assert score("popup", seen("Continue"), popup_at=11.5)["success"]  # beat the popup


def test_one_action_baseline_looks_again_after_every_action():
    world = World(screen((300, 300, "Save")))
    steps = [click("One", 1, 1), click("Two", 2, 2), DONE]
    model = MockProvider(lambda r: steps[len(r.history):])
    asyncio.run(run_baseline(AgentState(), model, world, world.capture, "both", RateLimiter(1000), True))
    assert world.actions == [("click", 1, 1), ("click", 2, 2)]
    assert [r.history for r in model.requests] == [(), ("click One",), ("click One", "click Two")]


def test_baseline_finishes_one_instruction_before_the_next():
    async def go():
        class Over:
            over = True
        said, log = asyncio.Queue(), []

        async def act(text):
            log.append(f"start {text}")
            await asyncio.sleep(0.01)
            log.append(f"end {text}")
        for text in ("blue", "green"):
            said.put_nowait(text)
        await drive_baseline(AgentState(), Over(), said, act)
        return log
    assert asyncio.run(go()) == ["start blue", "end blue", "start green", "end green"]


def test_stages_add_up_to_the_time_of_the_action():
    events = [{"t": 10.4, "event": "intent", "final": True},
              {"t": 10.41, "event": "stage", "call_id": 1, "name": "marks", "seconds": 0.01},
              {"t": 10.41, "event": "call_start", "call_id": 1},
              {"t": 10.42, "event": "stage", "call_id": 1, "name": "encode", "seconds": 0.01},
              {"t": 10.62, "event": "stage", "call_id": 1, "name": "headers", "seconds": 0.2},
              {"t": 10.7, "event": "first_token", "call_id": 1}, {"t": 10.75, "event": "act"}]
    parts = stages(events, 10)
    assert parts["hear"] == 400 and parts["first token"] == 80 and parts["reply to action"] == 50
    assert sum(parts.values()) == 750
    assert stages([], 10) == {}


def test_quota_delays_are_left_out_of_speed_but_still_counted():
    base = {"task": "static", "run": 1, "mocked": False, "error": "", "invalid": "", "success": True, "wrong_clicks": 0,
            "calls": 1, "tokens_in": 1000, "tokens_out": 100, "cut_short": 0, "stages": {},
            "first_ms": 500, "task_ms": 500, "refused": 0, "quota_wait_ms": 0}
    slow = {**base, "first_ms": 9000, "task_ms": 9000, "refused": 1}
    assert counts_for_speed(base) and not counts_for_speed(slow)
    assert not counts_for_speed({**base, "quota_wait_ms": 800})
    text = summary([{**base, "mode": "agent"}, {**slow, "mode": "agent"}])
    assert "2/2 succeeded" in text and "9000" not in text and "1 run(s) not timed" in text


def test_a_covered_page_is_reported_but_not_scored():
    ok = {"task": "static", "run": 1, "mode": "agent", "mocked": False, "error": "", "invalid": "",
          "success": True, "wrong_clicks": 0, "calls": 1, "tokens_in": 1, "tokens_out": 1,
          "cut_short": 0, "stages": {}, "first_ms": 500, "task_ms": 500, "refused": 0, "quota_wait_ms": 0}
    text = summary([{**ok, "run": 2, "success": False, "first_ms": None, "invalid": "Shell_TrayWnd"}, ok])
    assert "1/1 succeeded" in text and "run 2 invalid because of Shell_TrayWnd" in text


def test_p95_only_with_enough_runs():
    assert "p95" not in spread(list(range(19))) and "p95" in spread(list(range(20)))
    assert spread([]) == "no valid times"


def test_waiting_for_two_calls_uses_neither():
    async def go():
        r = RateLimiter(2, window_s=0.1)
        await r.acquire()
        wait = r.delay(2)
        await asyncio.sleep(wait + 0.001)
        return wait, await r.acquire(), await r.acquire()
    waited, one, two = asyncio.run(go())
    assert 0.03 < waited < 0.12 and one < 0.02 and two < 0.02


def test_a_stopped_benchmark_carries_on_with_what_is_missing():
    everything = plan(["static", "form"], ["baseline", "agent"], 2, 1, [])
    assert everything[:5] == [("static", 1, "baseline"), ("static", 1, "agent"), ("form", 1, "baseline"),
                              ("form", 1, "agent"), ("form", 1, "one-action")]
    assert everything[5:] == [("static", 2, "agent"), ("static", 2, "baseline"),
                              ("form", 2, "agent"), ("form", 2, "baseline")]
    row = lambda run, mode, invalid="": {"task": "static", "run": run, "mode": mode, "invalid": invalid, "killed": False}
    done = [row(1, "baseline"), row(1, "agent", "the daily free limit")]
    left = plan(["static"], ["baseline", "agent"], 1, 0, done)
    assert left == [("static", 1, "agent")]  # an invalid run does not count, a failed one does
