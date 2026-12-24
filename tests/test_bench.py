"""The baseline, and how the benchmark scores and reports."""
import asyncio

from rtagent.baseline import run_baseline
from rtagent.bench import Task, cost, counts_for_speed, judge, spread, summary
from rtagent.cloud import ProviderError
from rtagent.infer import RateLimiter
from rtagent.provider import MockProvider
from rtagent.state import AgentState
from test_loops import DONE, World, click
from test_units import screen

TASK = Task("click archive", ("Archive",))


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


def test_a_refused_baseline_call_is_logged_and_sets_the_wait():
    def refuse(_):
        raise ProviderError(429, "slow down", "9")
    limiter = RateLimiter(2.8)
    state, world, _ = baseline(refuse, limiter=limiter)
    assert world.actions == [] and 8.5 < limiter.delay() <= 9
    c = cost(state.events)
    assert c["refused"] == 1 and c["calls_without_usage"] == 1


def seen(*targets):
    return [{"target": t, "t": 10 + i} for i, t in enumerate(targets, 1)]


def test_the_page_decides_success_and_wrong_clicks():
    good = judge(TASK, seen("Archive"), 10)
    assert good["success"] and good["first_ms"] == good["task_ms"] == 1000
    late = judge(TASK, seen("Export", "Archive"), 10)
    assert not late["success"] and late["wrong_clicks"] == 1 and late["first_ms"] == 2000
    assert not judge(TASK, seen("Archive", "Archive"), 10)["success"]  # clicked twice
    missed = judge(TASK, seen(""), 10)  # empty space
    assert missed["wrong_clicks"] == 1 and missed["first_ms"] is None
    assert not judge(TASK, [], 10)["success"]


def test_quota_delays_are_left_out_of_speed_but_still_counted():
    base = {"task": "static", "run": 1, "mocked": False, "error": "", "invalid": "", "success": True, "wrong_clicks": 0,
            "calls": 1, "tokens_in": 1000, "tokens_out": 100, "list_price_usd": 0.0012,
            "first_ms": 500, "task_ms": 500, "refused": 0, "quota_wait_ms": 0}
    slow = {**base, "first_ms": 9000, "task_ms": 9000, "refused": 1}
    assert counts_for_speed(base) and not counts_for_speed(slow)
    assert not counts_for_speed({**base, "quota_wait_ms": 800})
    text = summary([{**base, "mode": "agent"}, {**slow, "mode": "agent"}])
    assert "2/2 succeeded" in text and "9000" not in text and "1 run(s) not timed" in text


def test_a_covered_page_is_reported_but_not_scored():
    ok = {"task": "static", "run": 1, "mode": "agent", "mocked": False, "error": "", "invalid": "",
          "success": True, "wrong_clicks": 0, "calls": 1, "tokens_in": 1, "tokens_out": 1,
          "list_price_usd": 0, "first_ms": 500, "task_ms": 500, "refused": 0, "quota_wait_ms": 0}
    text = summary([{**ok, "run": 2, "success": False, "first_ms": None, "invalid": "Shell_TrayWnd"}, ok])
    assert "1/1 succeeded" in text and "run 2 invalid, page covered by Shell_TrayWnd" in text


def test_p95_only_with_enough_runs():
    assert "p95" not in spread(list(range(19))) and "p95" in spread(list(range(20)))
    assert spread([]) == "no valid times"


def test_waiting_for_two_calls_uses_neither():
    async def go():
        r = RateLimiter(2, window_s=0.1)
        await r.acquire()
        waited = await r.ready(2)
        return waited, await r.acquire(), await r.acquire()
    waited, one, two = asyncio.run(go())
    assert 0.03 < waited < 0.12 and one < 0.02 and two < 0.02
