import asyncio

import pytest

from rtagent.listen import ListenConfig, Listener, is_stop, join_segments
from rtagent.state import AgentState
from test_loops import DONE, agent, click, line, outcomes, until

CFG = ListenConfig(late_word_s=0.03, join_s=0.1, join_unfinished_s=0.3)


def hear(*steps, state=None):
    """steps: "(" speech starts, ")" speech ends, a number waits, (text, kind) is a message."""
    state = state or AgentState()

    async def go():
        ear = Listener(state, CFG)
        for s in steps:
            if s == "(":
                ear.speech_started()
            elif s == ")":
                ear.speech_ended()
            elif isinstance(s, float):
                await asyncio.sleep(s)
            else:
                ear.segment(*s)
    asyncio.run(go())
    return [e["text"] for e in state.events if e["event"] == "intent" and e["final"]], state


def test_a_finished_sentence_acts_at_once():
    acted, _ = hear("(", ("Click the", "partial"), ")", ("Click the archive button", "finalized"))
    assert acted == ["Click the archive button"]


def test_a_late_last_word_is_waited_for():  # clip 3
    acted, s = hear("(", ")", ("Click", "finalized"), 0.01, ("start", "final"))
    assert acted == ["Click start"]


def test_a_fragment_never_acts():
    acted, s = hear("(", ")", ("then click", "finalized"), 0.06)
    assert acted == [] and s.events[-1]["event"] == "incomplete"


def test_a_long_pause_after_a_fragment_still_joins():
    acted, _ = hear("(", ")", ("Click", "finalized"), 0.2, "(", ")", ("Continue.", "finalized"))
    assert acted == ["Click Continue."]


def test_a_correction_joins_and_keeps_history():  # clip 5
    acted, s = hear("(", ")", ("Click blue.", "finalized"), "(", ("um", "partial"), ("no wait", "partial"),
                    ("no wait, click green", "partial"), ")", ("no wait, click green.", "finalized"))
    assert acted == ["Click blue.", "Click blue. no wait, click green."]


def test_a_new_instruction_after_a_while_stands_alone():
    acted, _ = hear("(", ")", ("Click blue.", "finalized"), 0.15, "(", ")", ("Scroll down", "finalized"))
    assert acted == ["Click blue.", "Scroll down"]


def test_a_cough_does_not_disturb_the_work():
    acted, s = hear("(", ")", ("Click blue.", "finalized"), "(", ("um", "partial"), ")", ("Um.", "finalized"),
                    0.15, "(", ")", ("", "finalized"))
    assert acted == ["Click blue."] and s.intent_version == 1


def test_saying_the_same_thing_again_later_is_a_new_request():
    again = ["(", ("Click next", "partial"), ")", ("Click next.", "finalized")]
    acted, s = hear(*again, 0.15, *again)
    assert acted == ["Click next."] * 2 and s.intent_version == 2


def test_resuming_before_the_reply_arrives_does_not_act_early():
    acted, _ = hear("(", ")", "(", ("Set the name", "finalized"), ")", ("to Asha", "finalized"))
    assert acted == ["Set the name to Asha"]


@pytest.mark.parametrize("text,stops", [
    ("Stop.", True), ("Never mind", True), ("click blue, never mind", True), ("Cancel that.", True),
    ("click stop", False), ("press cancel", False), ("stop the video", False), ("", False)])
def test_stop_words(text, stops):
    assert is_stop(text) is stops


def test_one_misheard_word_never_acts():  # "Click" once arrived as "Cliff"
    acted, s = hear("(", ")", ("Cliff", "finalized"), 0.05, "(", ")", ("click the archive button.", "finalized"))
    assert acted == ["Cliff click the archive button."]


def test_a_click_waits_while_the_user_is_speaking_again():
    async def go(then, clicks):
        async with agent(lambda r: [click(), DONE], first_token_s=0.03) as (s, w, m):
            ear = Listener(s, ListenConfig())
            ear.speech_started(); ear.speech_ended(); ear.segment("Click save", "finalized")
            await until(lambda: m.requests)
            ear.speech_started()
            await asyncio.sleep(0.08)
            assert w.actions == [] and s.executing  # the model answered; the click is held
            ear.speech_ended(); ear.segment(then, "finalized")
            await asyncio.sleep(0.1)
            assert len(w.actions) == clicks
    asyncio.run(go("um", 1))  # just a noise, so carry on
    asyncio.run(go("never mind", 0))


def test_stop_cancels_the_model_call_without_a_new_one():
    async def go():
        async with agent(lambda r: [click(), DONE], first_token_s=0.1) as (s, w, m):
            ear = Listener(s, CFG)
            ear.speech_started(); ear.speech_ended(); ear.segment("Click save", "finalized")
            await until(lambda: m.requests)
            ear.speech_started(); ear.segment("stop", "partial")
            await until(lambda: m.aborted)
            ear.speech_ended(); ear.segment("Stop.", "finalized")
            await asyncio.sleep(0.15)
            assert w.actions == [] and len(m.requests) == 1
            ear.speech_started(); ear.speech_ended(); ear.segment("Click save", "finalized")
            await until(lambda: "done" in outcomes(s))  # and it still works afterwards
            assert w.actions == [("click", 300, 300)]
    asyncio.run(go())


def test_correction_tells_the_model_what_was_already_done():
    async def go():
        async with agent(lambda r: [line("scroll", dy=len(r.history) + 1), DONE]) as (s, w, m):
            ear = Listener(s, ListenConfig())
            ear.speech_started(); ear.speech_ended(); ear.segment("Scroll down", "finalized")
            await until(lambda: "done" in outcomes(s))
            ear.speech_started(); ear.speech_ended(); ear.segment("scroll more", "finalized")
            await until(lambda: outcomes(s).count("done") == 2)
            assert m.requests[1].instruction == "Scroll down scroll more" and m.requests[1].history
    asyncio.run(go())


def test_back_to_back_commands_after_completion_stay_separate():
    async def go():
        async with agent(lambda r: [click(), DONE]) as (s, w, m):
            ear = Listener(s, ListenConfig())
            ear.speech_started(); ear.speech_ended(); ear.segment("Click Archive", "finalized")
            await until(lambda: outcomes(s).count("done") == 1)
            ear.speech_started(); ear.speech_ended(); ear.segment("Click Settings", "finalized")
            await until(lambda: outcomes(s).count("done") == 2)
            assert m.requests[1].instruction == "Click Settings" and not m.requests[1].history
            # Repeating the same completed command immediately also works as a fresh request.
            ear.speech_started(); ear.speech_ended(); ear.segment("Click Settings", "finalized")
            await until(lambda: outcomes(s).count("done") == 3)
            assert m.requests[2].instruction == "Click Settings" and not m.requests[2].history
    asyncio.run(go())


def test_overlapping_and_glued_words_are_deduplicated():
    assert join_segments("ClickBlue", "blue") == "Click blue"
    assert join_segments("Click the", "Click the Archive button") == "Click the Archive button"
    assert join_segments("Click blue", "blue, no wait, click green") == "Click blue no wait, click green"
    acted, _ = hear("(", ")", ("ClickBlue", "finalized"), "(", ")", ("blue", "finalized"))
    assert acted == ["Click blue"]


def test_sustained_barge_in_cancels_inflight_call_before_words_arrive():
    from rtagent.infer import InferConfig

    async def go():
        cfg = InferConfig(calls_per_min=1000, partial_debounce_s=0.0, settle_s=0.0,
                          early_calls=False, barge_in_cancel_s=0.04)
        async with agent(lambda r: [click("Green" if "green" in r.instruction.lower() else "Blue"), DONE],
                         cfg=cfg, first_token_s=0.2) as (s, w, m):
            ear = Listener(s, ListenConfig())
            ear.speech_started(); ear.speech_ended(); ear.segment("Click blue", "finalized")
            await until(lambda: m.requests)
            ear.speech_started()  # sustained barge-in, before STT sends any words
            await until(lambda: m.aborted == [1])
            assert any(e["event"] == "call_cancelled" and e.get("reason") == "barge_in" for e in s.events)
            ear.speech_ended(); ear.segment("no wait click green", "finalized")
            await until(lambda: "done" in outcomes(s))
            assert len(w.actions) == 1 and len(m.requests) == 2
    asyncio.run(go())


def test_sustained_barge_in_that_was_only_filler_recovers():
    from rtagent.infer import InferConfig

    async def go():
        cfg = InferConfig(calls_per_min=1000, partial_debounce_s=0.0, settle_s=0.0,
                          early_calls=False, barge_in_cancel_s=0.03)
        async with agent(lambda r: [click(), DONE], cfg=cfg, first_token_s=0.15) as (s, w, m):
            ear = Listener(s, ListenConfig())
            ear.speech_started(); ear.speech_ended(); ear.segment("Click save", "finalized")
            await until(lambda: m.requests)
            ear.speech_started()
            await until(lambda: m.aborted == [1])
            ear.speech_ended(); ear.segment("ummm", "finalized")  # only filler
            await until(lambda: "done" in outcomes(s))
            assert w.actions == [("click", 300, 300)] and len(m.requests) == 2
    asyncio.run(go())


def test_listen_gates_silence_and_flushes_preroll():
    from contextlib import asynccontextmanager
    from rtagent.listen import listen
    from test_speech import sound

    sent, finalized = [], []

    @asynccontextmanager
    async def fake_connect(on_segment):
        class FakeSpeech:
            async def send(self, data: bytes) -> None:
                sent.append(data)

            async def finalize(self) -> None:
                finalized.append(1)
                on_segment("Click save", "finalized")
        yield FakeSpeech()

    async def stream():
        # 2 s silence, 0.4 s speech, 2 s silence
        for c in sound(2000, 5) + sound(400, 3000) + sound(2000, 5):
            yield c

    state = AgentState()
    asyncio.run(listen(state, stream(), ListenConfig(preroll_ms=200, postroll_ms=200, keepalive_s=60), connect=fake_connect))
    stats = next(e for e in state.events if e["event"] == "audio_stats")
    assert finalized == [1]
    # Sent only ~200 ms preroll + ~340 ms speech + 300 ms silence tail + 200 ms postroll (~1.04 s) out of 4.4 s!
    assert stats["bytes_sent"] < stats["bytes_total"] * 0.35
    assert all(len(frame) == len(sound(20, 5)[0]) for frame in sent)  # keeps fixed 20 ms frames
