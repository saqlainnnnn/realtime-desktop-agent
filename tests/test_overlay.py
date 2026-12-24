from rtagent.overlay import CaptionText, plain, wait_text


def test_captions_follow_a_whole_turn():
    c, seen = CaptionText(), []
    for e in [{"event": "listening"}, {"event": "speech_start"},
              {"event": "intent", "text": "Click the", "final": False},
              {"event": "speech_end", "stopped_at": 10.0},
              {"event": "intent", "text": "Click the archive button", "final": True},
              {"event": "act", "t": 10.8, "action": "click", "label": "Archive"},
              {"event": "act", "t": 12.0, "action": "click", "label": "Next"}]:
        c.update(e)
        seen.append((c.view[0], c.view[2]))
    assert seen == [("", "Listening"), ("", "Hearing you"), ("Click the", "Hearing you"),
                    ("Click the", "Hearing you"), ("Click the archive button", "Thinking"),
                    ("Click the archive button", "Click Archive   0.80 s after you stopped"),
                    ("Click the archive button", "Click Next")]


def test_captions_ask_before_something_risky():
    c = CaptionText()
    assert c.update({"event": "confirm", "label": "Delete"}) and "F8" in c.view[2]
    assert not c.update({"event": "stage"})


def test_terminal_shows_each_instruction_once():
    said = [("Click the", False), ("Click the archive", False), ("Click the archive button.", True)]
    lines = [plain({"event": "intent", "text": t, "final": f}) for t, f in said]
    assert [x for x in lines if x] == ['heard: "Click the archive button."']


def test_the_timer_counts_down_and_names_the_daily_limit():
    assert wait_text(12.3) == "Waiting for Groq's free limit: 13 s"
    assert wait_text(0.2).endswith("1 s")
    assert "daily" in wait_text(691) and "12 min" in wait_text(691)
