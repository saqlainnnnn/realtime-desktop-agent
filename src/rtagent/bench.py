"""Baseline against agent, on full-screen test pages. Uses your mouse.

    ./win -m rtagent.bench                        # fake model: checks the benchmark itself
    ./win -m rtagent.bench --model groq --runs 5  # real numbers

Your recordings in runs/clips are played into the same speech service for both. Time
runs from the end of your voice to what the page itself saw. Every run is saved, also
the failed ones. Ctrl+Alt+Q stops everything."""
import argparse
import asyncio
import gc
import hashlib
import json
import os
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .agent import KILL_KEY, ROOT, desktop, desktop_agent
from .baseline import GIVE_UP_WAIT_S, run_baseline
from .cloud import load_keys, make_provider
from .commands import Frame
from .infer import FREE_CALLS_PER_MIN, InferConfig, RateLimiter
from .listen import ListenConfig, listen
from .overlay import WaitTimer
from .provider import InferRequest, MockProvider
from .speech import CHUNK_BYTES, CHUNK_MS, RATE, Endpointer, make_speech, read_wav, replay
from .state import AgentState
from .testpage import kiosk, until

PRICE_IN, PRICE_OUT = 0.80, 4.00  # $ per million tokens, Groq's list price; we pay nothing
POPUP_AFTER_S = 0.5  # after the voice ends: both have taken their screenshot, neither has a reply
LISTEN_ON_S = 1.5  # text arrives well within this after the voice ends
MODES = ("baseline", "agent")


@dataclass(frozen=True)
class Task:
    say: str
    clip: str
    # Parts of the recording to play, in seconds. Leaves out silence and stray noise; for
    # the form it shortens two pauses to 0.2 s, so the sentence is one instruction.
    keep: tuple[tuple[float, float], ...]
    buttons: tuple[str, ...]  # what must be clicked, in this order
    form: dict[str, str] = field(default_factory=dict)
    calls: int = 2  # free-tier calls to have ready before starting


TASKS = {
    "static": Task("Click the Archive button", "1", ((0.5, 3.8),), ("Archive",)),
    "form": Task("Set the name to Asha, the city to Pune, then click Save", "2",
                 ((0.0, 2.44), (2.62, 3.94), (4.08, 5.4)), ("Save",), {"name": "Asha", "email": "", "city": "Pune"}),
    "moving": Task("Click Start", "3", ((4.2, 6.2),), ("Start",)),
    "popup": Task("Click Continue", "4", ((2.3, 4.5),), ("Close", "Continue"), calls=3),
    "changed": Task("Click Blue ... no wait, click Green", "5", ((0.2, 6.9),), ("Green",)),
}


def load_clip(task: Task) -> tuple[list[bytes], float]:
    """The audio, and when in it the voice ends."""
    whole = b"".join(read_wav(ROOT / "runs" / "clips" / f"{task.clip}.wav"))
    at = lambda s: int(s * RATE) * 2
    data = b"".join(whole[at(a):at(b)] for a, b in task.keep)
    chunks = [data[i:i + CHUNK_BYTES] for i in range(0, len(data) - CHUNK_BYTES + 1, CHUNK_BYTES)]
    ears, silence_ms, ends = Endpointer(), ListenConfig().silence_ms, []
    for i, chunk in enumerate(chunks + [bytes(CHUNK_BYTES)] * (silence_ms // CHUNK_MS + 1)):
        if ears.feed(chunk) == "end":
            ends.append(((i + 1) * CHUNK_MS - silence_ms) / 1000)
    return chunks, ends[-1]


def judge(task: Task, clicks: list[dict], inputs: list[dict], popup_at: float | None, voice_end: float) -> dict:
    """Success and wrong clicks, from the page's own events only."""
    clicks = [c for c in clicks if c["target"] != "field"]
    seen, wanted = [c["target"] for c in clicks], task.buttons
    if "Close" in wanted and not (popup_at and (not clicks or popup_at < clicks[0]["t"])):
        wanted = tuple(b for b in wanted if b != "Close")  # clicked before the popup came
    right = [c["t"] for c in clicks if c["target"] in wanted]
    typed = [i["t"] for i in inputs if i["value"] and task.form.get(i["name"], "").startswith(i["value"])]
    form_ok = not task.form or bool(clicks) and clicks[-1]["form"] == task.form
    success = tuple(seen) == wanted and form_ok
    first = min(typed + right, default=None)
    return {"success": success, "clicked": seen, "wrong_clicks": sum(t not in wanted for t in seen),
            "form": clicks[-1]["form"] if clicks and task.form else {},
            "first_ms": None if first is None else round((first - voice_end) * 1000),
            "task_ms": round((right[-1] - voice_end) * 1000) if success else None}


def cost(events: list[dict]) -> dict:
    used = [e for e in events if e["event"] == "usage"]
    starts = [e for e in events if e["event"] == "call_start"]
    refused = sum(e["event"] == "call_error" and "HTTP 429" in e["error"] for e in events)
    tokens_in, tokens_out = (sum(e[k] for e in used) for k in ("input_tokens", "output_tokens"))
    return {"calls": len(starts), "refused": refused, "cut_short": len(starts) - len(used) - refused,
            "tokens_in": tokens_in, "tokens_out": tokens_out,
            "quota_wait_ms": round(1000 * sum(e["quota_wait_s"] for e in starts))}


def stages(events: list[dict], voice_end: float) -> dict[str, int]:
    """Where the time went before the first action that followed the last instruction, in ms."""
    heard = [e["t"] for e in events if e["event"] == "intent" and e["final"]]
    acts = [e["t"] for e in events if e["event"] == "act" and heard and e["t"] > heard[-1]]
    if not acts:
        return {}
    calls = [e for e in events if e["event"] == "call_start" and e["t"] < acts[0]]
    if not calls:
        return {}
    call = calls[-1]["call_id"]
    out = {"hear": heard[-1] - voice_end}
    out |= {e["name"]: e["seconds"] for e in events if e["event"] == "stage" and e["call_id"] == call}
    token = next((e["t"] for e in events if e["event"] == "first_token" and e["call_id"] == call), None)
    if token is None or token > acts[0]:
        return {}
    out["first token"] = token - calls[-1]["t"] - out.get("encode", 0) - out.get("headers", 0)
    out["reply to action"] = acts[0] - token
    return {k: round(v * 1000) for k, v in out.items()}


def counts_for_speed(r: dict) -> bool:
    """The free tier's waits say nothing about either design."""
    return r["first_ms"] is not None and not r["refused"] and r["quota_wait_ms"] < 5


def spread(values: list[int]) -> str:
    if not values:
        return "no valid times"
    text = f"median {statistics.median(values):.0f} ms, range {min(values)} to {max(values)}"
    if len(values) >= 20:  # below that, a p95 is just the slowest run
        text += f", p95 {statistics.quantiles(values, n=20, method='inclusive')[-1]:.0f}"
    return f"{text}, all {values}"


def summary(results: list[dict]) -> str:
    out = []
    timed = [r for r in results if r["calls"] > r["cut_short"] + r["refused"]]
    full_calls = sum(r["calls"] - r["cut_short"] - r["refused"] for r in timed)
    typical = [sum(r[k] for r in timed) / full_calls if full_calls else 0 for k in ("tokens_in", "tokens_out")]
    for task, mode in dict.fromkeys((r["task"], r["mode"]) for r in results):
        every = [r for r in results if (r["task"], r["mode"]) == (task, mode)]
        # Another window over the page breaks the test, whichever design is running.
        out += [f"{task} / {mode}: run {r['run']} invalid because of {r['invalid']}"
                for r in every if r["invalid"]]
        rs = [r for r in every if not r["invalid"]]
        if not rs:
            continue
        out.append(f"{task} / {mode}{'  (FAKE MODEL)' if rs[0]['mocked'] else ''}: "
                   f"{sum(r['success'] for r in rs)}/{len(rs)} succeeded, "
                   f"{sum(r['wrong_clicks'] for r in rs)} wrong clicks")
        if mode == "one-action":  # several calls a run, so the free limit always gets in the way
            fast = [r for r in rs if r["task_ms"] is not None and not r["refused"]]
            out += [f"  first correct action: {spread([r['first_ms'] for r in fast])}",
                    f"  whole task, free-limit waits subtracted: "
                    f"{spread([r['task_ms'] - r['quota_wait_ms'] for r in fast])}"]
        else:
            fast = [r for r in rs if counts_for_speed(r)]
            out += [f"  first correct action: {spread([r['first_ms'] for r in fast])}",
                    f"  whole task: {spread([r['task_ms'] for r in fast if r['task_ms'] is not None])}"]
        parts = [r["stages"] for r in fast if r["stages"]]
        if parts:
            out.append("  median ms: " + ", ".join(
                f"{k} {statistics.median([p[k] for p in parts if k in p]):.0f}" for k in parts[0]))
        cut = 0 if rs[0]["mocked"] else sum(r["cut_short"] for r in rs)  # the fake one reports no tokens
        tokens = [sum(r[k] for r in rs) for k in ("tokens_in", "tokens_out")]
        # A cancelled call never reports its tokens, so assume a typical full one.
        dollars = sum((t + cut * u) * price for t, u, price in zip(tokens, typical, (PRICE_IN, PRICE_OUT))) / 1e6
        out.append(f"  {sum(r['calls'] for r in rs)} calls, {tokens[0]} tokens in, {tokens[1]} out, "
                   f"${dollars:.4f} at list price" + (f" ({cut} cancelled call(s) estimated)" if cut else ""))
        if left := len(rs) - len(fast):
            out.append(f"  {left} run(s) not timed: no correct action, or held up by the free limit")
        out += [f"  run {r['run']} broke: {r['error']}" for r in rs if r["error"]]
    return "\n".join(out)


def is_blue(image: np.ndarray, x: float, y: float) -> bool:
    """The test page's button colour."""
    h, w = image.shape[:2]
    x, y = round(x), round(y)
    return 0 <= x < w and 0 <= y < h and abs(image[y, x].astype(int) - (0xA8, 0x5F, 0x2F)).max() <= 12


def page_visible(image: np.ndarray, ready: dict) -> bool:
    """Every button that stands still, just inside its left edge. The page reports ready
    before Windows has finished showing it."""
    return all(is_blue(image, (x + 6) * ready["dpr"], (y + h / 2) * ready["dpr"])
               for name, (x, y, w, h) in ready["rects"].items() if name[0].isupper() and name != "Start")


def fake_model(name: str, ready: dict) -> MockProvider:
    """Answers correctly for the picture it was given, at roughly Groq's speed."""
    dpr, rects = ready["dpr"], ready["rects"]

    def click(label: str, x: float, y: float) -> dict:
        return {"action": "click", "x": round(x * dpr), "y": round(y * dpr), "label": label}

    def middle(label: str) -> dict:
        x, y, w, h = rects[label]
        return click(label, x + w / 2, y + h / 2)

    def reply(r: InferRequest) -> list[str]:
        image = r.frame.image
        if name == "form":
            said = r.instruction.lower()
            commands = [{**middle(f), "action": "type", "text": TASKS["form"].form[f]}
                        for f in ("name", "city") if f in said]
            commands += [middle("Save")] if "save" in said else []
        elif name == "moving":
            _, y, w, h = rects["Start"]
            left = next(x for x in range(image.shape[1]) if is_blue(image, x, (y + 6) * dpr))
            commands = [click("Start", left / dpr + w / 2, y + h / 2)]
        elif name == "popup":
            x, y, w, h = rects["Continue"]
            close = click("Close", x + 180 + 75, y + 110 + 23)
            if is_blue(image, close["x"] - 60 * dpr, close["y"]):
                return [json.dumps(close)]
            commands = [middle("Continue")]
        elif name == "changed":
            commands = [middle("Green" if "green" in r.instruction.lower() else "Blue")]
        else:
            commands = [middle("Archive")]
        done = sum(not h.endswith("Close") for h in r.history)
        return [json.dumps(c) for c in (*commands[done:], {"action": "done"})]
    return MockProvider(reply, first_token_s=0.3, chunk_s=0.01)


class Voice:
    """Plays a recording once, then silence."""

    def __init__(self, task: Task, at_end=lambda: None) -> None:
        self._chunks, self._length = load_clip(task)
        self._at_end = at_end  # called POPUP_AFTER_S after the voice ends
        self.ended = float("inf")

    async def play(self):
        self.ended = time.perf_counter() + self._length
        asyncio.get_running_loop().call_later(self._length + POPUP_AFTER_S, self._at_end)
        silence = [bytes(CHUNK_BYTES)] * (60_000 // CHUNK_MS)
        async for chunk in replay(self._chunks + silence):
            yield chunk

    @property
    def over(self) -> bool:
        return time.perf_counter() > self.ended + LISTEN_ON_S


def out_of_quota(events: list[dict]) -> bool:
    """A wait this long means the daily limit, so the run cannot finish."""
    return any(e["event"] == "call_error" and e.get("retry_after", 0) > GIVE_UP_WAIT_S for e in events)


async def drive_agent(state: AgentState, voice: Voice) -> None:
    await until(lambda: state.killed or out_of_quota(state.events) or voice.over and state.intent_final
                and state.finished_version == state.intent_version, 90)


async def drive_baseline(state: AgentState, voice: Voice, said: asyncio.Queue, act) -> None:
    """Finishes each instruction before it takes the next one."""
    while not state.killed and not (voice.over and said.empty()):
        try:
            text = await asyncio.wait_for(said.get(), 0.05)
        except TimeoutError:
            continue
        await act(text)


async def one_run(mode: str, name: str, run: int, provider, limiter: RateLimiter, timer: WaitTimer,
                  early_calls: bool = False) -> tuple[dict, list[dict]]:
    task, page_run = TASKS[name], f"{mode}{run}"
    result = {"task": name, "mode": mode, "run": run, "seed": 1000 + run, "error": "", "killed": False,
              "invalid": "", "mocked": provider is None}
    clicks, inputs, popups, events, voice = [], [], [], [], None
    try:
        # Enough quota for a second look, so the free tier's wait falls between runs
        # and not while the page is open.
        if (delay := limiter.delay(task.calls)) > 0:
            timer.start(delay)
            await asyncio.sleep(delay)
        # The same seed gives both the same button layout.
        async with kiosk(name, page_run, result["seed"], ignore_taskbar=True) as (server, ready, covered, to_front):
            model = provider or fake_model(name, ready)
            voice = Voice(task, lambda: server.popups.add(page_run))
            agent = mode == "agent"
            opened = (desktop_agent(model, live=True, cfg=InferConfig(early_calls=early_calls),
                                    on_event=timer.event, limiter=limiter, use_uia=False)
                      if agent else desktop(model, timer.event))
            async with opened as up:
                state = up if agent else up[0]
                state.covered_by, events = covered, state.events
                jobs = []
                try:
                    await to_front()
                    if agent:
                        await until(lambda: state.frame and page_visible(state.frame.image, ready))
                        jobs = [asyncio.create_task(listen(state, voice.play())),
                                asyncio.create_task(drive_agent(state, voice))]
                    else:
                        from .win import WindowsInput
                        screen, hands, said = up[1], WindowsInput(), asyncio.Queue()
                        async with asyncio.timeout(10):
                            while not page_visible((await screen.capture()).image, ready):
                                await asyncio.sleep(0.05)
                        # The same ears, but each instruction stands alone and cannot change.
                        ears = AgentState(lambda e: e["event"] == "intent" and e["final"] and said.put_nowait(e["text"]))
                        jobs = [asyncio.create_task(listen(ears, voice.play(), ListenConfig(join_s=0))),
                                asyncio.create_task(drive_baseline(state, voice, said, lambda text: run_baseline(
                                    state, model, hands, screen.capture, text, limiter, mode == "one-action")))]
                    done, _ = await asyncio.wait(jobs, timeout=150, return_when=asyncio.FIRST_COMPLETED)
                    for job in done:
                        job.result()  # raises what went wrong
                    if jobs[1] not in done:
                        raise TimeoutError("the run did not finish")
                    await asyncio.sleep(0.3)  # a late or second click must still count
                finally:
                    for job in jobs:
                        job.cancel()
                    await asyncio.gather(*jobs, return_exceptions=True)
                    clicks, inputs, popups = (server.of(page_run, k) for k in ("click", "input", "popup_shown"))
                    result["invalid"] = next((e["covered_by"] for e in events if e["event"] == "wrong_screen"), "")
                    if out_of_quota(events):
                        result["invalid"] = "the daily free limit"
                    result["killed"] = state.killed and not result["invalid"]
                    state.log("page_saw", voice_ended=voice.ended, clicks=clicks, inputs=inputs, popups=popups)
    except (Exception, SystemExit) as e:
        result["error"] = repr(e)
    finally:
        gc.collect()
    ended = voice.ended if voice and voice.ended < float("inf") else 0.0
    popup_at = popups[0]["t"] if popups else None
    return {**result, **judge(task, clicks, inputs, popup_at, ended), **cost(events),
            "stages": stages(events, ended)}, events


async def warm_up(provider, limiter: RateLimiter) -> None:
    """One call that is not scored: the first picture of a session is sometimes slow."""
    await limiter.acquire()
    blank = Frame(0, 0.0, np.full((1080, 1920, 3), 240, np.uint8))
    began = time.perf_counter()
    try:
        async for _ in provider.stream(InferRequest(0, blank, "Do nothing.", True)):
            pass
        print(f"  warm-up call, not scored: {(time.perf_counter() - began) * 1000:.0f} ms")
    except Exception as e:
        print(f"  warm-up call failed: {e}")
        limiter.refused(float(getattr(e, "retry_after", None) or 5))


def code_version() -> str:
    """Changes whenever anything that could affect a result does."""
    files = sorted(p for p in (ROOT / "src" / "rtagent").rglob("*") if p.suffix in {".py", ".html"})
    return hashlib.sha256(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in files)).hexdigest()[:12]


def load_results(folder: Path) -> list[dict]:
    files = sorted(folder.glob("*-try*.jsonl"), key=lambda p: p.stat().st_mtime)
    return [json.loads(p.read_text(encoding="utf-8").split("\n", 1)[0]) for p in files]


def plan(tasks: list[str], designs: list[str], runs: int, one_action_runs: int,
         results: list[dict]) -> list[tuple[str, int, str]]:
    """What is still to do. Whole rounds, so stopping anywhere leaves both designs even."""
    finished = {(r["task"], r["run"], r["mode"]) for r in results if not r["invalid"] and not r["killed"]}
    todo = []
    for run in range(1, runs + 1):
        for task in tasks:
            # Swap who goes first, so neither always gets the warmer connection.
            order = [m for m in (MODES if run % 2 else MODES[::-1]) if m in designs]
            if task == "form" and run <= one_action_runs:
                order.append("one-action")
            todo += [(task, run, mode) for mode in order if (task, run, mode) not in finished]
    return todo


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["mock", "groq", "gemini"], default="mock")
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--designs", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--runs", type=int, default=1, help="per task, for each design")
    p.add_argument("--one-action-runs", type=int, default=1, help="of the one-action baseline, on the form")
    p.add_argument("--calls-per-min", type=float, default=None,
                   help="model rate limit (defaults to GROQ_CALLS_PER_MIN or free-tier limit)")
    p.add_argument("--early-calls", action=argparse.BooleanOptionalAction, default=False,
                   help="allow the agent to start inference on partial speech")
    p.add_argument("--resume", help="name of a folder in runs/ to carry on with, e.g. after the daily limit")
    a = p.parse_args()
    load_keys(ROOT)
    folder = ROOT / "runs" / (a.resume or f"bench-{a.model}-{time.strftime('%m%d-%H%M%S')}")
    about = {"model": a.model, "code": code_version(), "early_calls": a.early_calls}
    if a.resume:
        before = json.loads((folder / "about.json").read_text(encoding="utf-8"))
        if before != about:
            raise SystemExit(f"Not the same benchmark any more: it was {before}, now {about}. Start a new one.")
    else:
        folder.mkdir(parents=True)
        (folder / "about.json").write_text(json.dumps(about), encoding="utf-8")
    results = load_results(folder)
    todo = plan(a.tasks, a.designs, a.runs, a.one_action_runs, results)
    provider = None if a.model == "mock" else make_provider(a.model)
    default_rpm = float(os.environ.get(
        f"{a.model.upper()}_CALLS_PER_MIN",
        30 if a.model == "gemini" else FREE_CALLS_PER_MIN,
    ))
    calls_per_min = a.calls_per_min or default_rpm
    limiter = RateLimiter(calls_per_min if provider else 1000)
    timer = WaitTimer()
    print(f"{KILL_KEY} stops everything. Please leave the mouse alone. {len(todo)} runs to do.")
    try:
        if provider and todo:
            await warm_up(provider, limiter)
        for task, run, mode in todo:
            for _ in range(2):  # an invalid run is repeated once
                r, events = await one_run(mode, task, run, provider, limiter, timer, early_calls=a.early_calls)
                results.append(r)
                # Saved after every run, so stopping early loses nothing.
                attempt = 1 + len(list(folder.glob(f"{task}-{run}-{mode}-try*.jsonl")))
                (folder / f"{task}-{run}-{mode}-try{attempt}.jsonl").write_text(
                    "".join(json.dumps(e) + "\n" for e in [{"event": "result", **r}, *events]), encoding="utf-8")
                verdict = "INVALID" if r["invalid"] else "ok" if r["success"] else "FAILED"
                print(f"  {task} {run} {mode}: {verdict}, first {r['first_ms']} ms, task {r['task_ms']} ms, "
                      f"clicked {r['clicked']} {r['invalid']}{r['error']}", flush=True)
                if r["killed"]:
                    print("stopped early")
                    return
                if out_of_quota(events):
                    print(f"The daily free limit is used up. Carry on later with --resume {folder.name}")
                    return
                if not r["invalid"]:
                    break
    finally:
        timer.close()
        if provider:
            await provider.aclose()
        if results:
            text = summary(results)
            (folder / "summary.txt").write_text(text + "\n", encoding="utf-8")
            print(text)
            print("logs:", folder)


if __name__ == "__main__":
    asyncio.run(main())
