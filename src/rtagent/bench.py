"""Baseline against agent, on the full-screen test page. Uses your mouse.

    ./win -m rtagent.bench                        # fake model: checks the benchmark itself
    ./win -m rtagent.bench --model groq --runs 5  # real numbers, one call per run or more

Time runs from the end of the instruction to what the page itself saw. Every run is
saved, also the failed ones. Ctrl+Alt+Q stops everything."""
import argparse
import asyncio
import json
import statistics
import time
from dataclasses import dataclass

from .agent import KILL_KEY, ROOT, desktop, desktop_agent
from .baseline import run_baseline
from .cloud import load_keys, make_provider
from .infer import InferConfig, RateLimiter
from .provider import MockProvider
from .testpage import kiosk, until

PRICE_IN, PRICE_OUT = 0.80, 4.00  # $ per million tokens, Groq's list price; we pay nothing


@dataclass(frozen=True)
class Task:
    say: str
    buttons: tuple[str, ...]  # what must be clicked, in this order


TASKS = {"static": Task("Click the Archive button", ("Archive",))}


def judge(task: Task, clicks: list[dict], began: float) -> dict:
    """Success and wrong clicks, from the page's own events only."""
    seen = [c["target"] for c in clicks if c["target"] != "field"]
    right = [c["t"] for c in clicks if c["target"] in task.buttons]
    success = tuple(seen) == task.buttons
    return {"success": success, "clicked": seen,
            "wrong_clicks": sum(t not in task.buttons for t in seen),
            "first_ms": round((right[0] - began) * 1000) if right else None,
            "task_ms": round((right[-1] - began) * 1000) if success else None}


def cost(events: list[dict]) -> dict:
    used = [e for e in events if e["event"] == "usage"]
    tokens_in, tokens_out = (sum(e[k] for e in used) for k in ("input_tokens", "output_tokens"))
    starts = [e for e in events if e["event"] == "call_start"]
    return {"calls": len(starts), "calls_without_usage": len(starts) - len(used),
            "tokens_in": tokens_in, "tokens_out": tokens_out,
            "list_price_usd": (tokens_in * PRICE_IN + tokens_out * PRICE_OUT) / 1e6,
            "quota_wait_ms": round(1000 * sum(e["quota_wait_s"] for e in starts)),
            "refused": sum(e["event"] == "call_error" and "HTTP 429" in e["error"] for e in events)}


def counts_for_speed(r: dict) -> bool:
    """The free tier's waits say nothing about either design."""
    return r["first_ms"] is not None and not r["refused"] and r["quota_wait_ms"] < 5


def spread(values: list[int]) -> str:
    if not values:
        return "no valid times"
    text = f"median {statistics.median(values):.0f} ms, range {min(values)}-{max(values)}"
    if len(values) >= 20:  # below that, a p95 is just the slowest run
        text += f", p95 {statistics.quantiles(values, n=20, method='inclusive')[-1]:.0f}"
    return f"{text}, all {values}"


def summary(results: list[dict]) -> str:
    out = []
    for task in dict.fromkeys(r["task"] for r in results):
        for mode in ("baseline", "agent"):
            every = [r for r in results if (r["task"], r["mode"]) == (task, mode)]
            # Another window over the page breaks the test, whichever design is running.
            rs = [r for r in every if not r["invalid"]]
            out += [f"{task} / {mode}: run {r['run']} invalid, page covered by {r['invalid']}"
                    for r in every if r["invalid"]]
            if not rs:
                continue
            fast = [r for r in rs if counts_for_speed(r)]
            mocked = "  (FAKE MODEL)" if rs[0]["mocked"] else ""
            out += [f"{task} / {mode}{mocked}: {sum(r['success'] for r in rs)}/{len(rs)} succeeded, "
                    f"{sum(r['wrong_clicks'] for r in rs)} wrong clicks",
                    f"  first correct click: {spread([r['first_ms'] for r in fast])}",
                    f"  whole task:          {spread([r['task_ms'] for r in fast if r['task_ms'] is not None])}",
                    f"  {sum(r['calls'] for r in rs)} calls, {sum(r['tokens_in'] for r in rs)} tokens in, "
                    f"{sum(r['tokens_out'] for r in rs)} out, "
                    f"${sum(r['list_price_usd'] for r in rs):.4f} at list price"]
            if left := len(rs) - len(fast):
                out.append(f"  {left} run(s) not timed: no correct click, or held up by the free limit")
            for r in rs:
                if r["error"]:
                    out.append(f"  run {r['run']} broke: {r['error']}")
    return "\n".join(out)


def fake_model(task: Task, ready: dict) -> MockProvider:
    """Answers correctly, at roughly Groq's speed."""
    def reply(_):
        lines = []
        for name in task.buttons:
            x, y, w, h = (v * ready["dpr"] for v in ready["rects"][name])
            lines.append({"action": "click", "x": round(x + w / 2), "y": round(y + h / 2), "label": name})
        return [json.dumps(c) for c in (*lines, {"action": "done"})]
    return MockProvider(reply, first_token_s=0.3, chunk_s=0.01)


def page_visible(image, ready: dict) -> bool:
    """Every button's own blue, just inside its left edge. The page reports ready
    before Windows has finished showing it."""
    for x, y, w, h in ready["rects"].values():
        at = image[round((y + h / 2) * ready["dpr"]), round((x + 6) * ready["dpr"])].astype(int)
        if abs(at - (0xA8, 0x5F, 0x2F)).max() > 12:
            return False
    return True


async def one_run(mode: str, name: str, run: int, provider, limiter: RateLimiter) -> tuple[dict, list[dict]]:
    task, page_run = TASKS[name], f"{mode}{run}"
    result = {"task": name, "mode": mode, "run": run, "seed": 1000 + run, "error": "", "killed": False, "invalid": "",
              "mocked": provider is None}
    began, clicks, events = 0.0, [], []
    try:
        # The same seed gives both the same button layout.
        async with kiosk(name, page_run, result["seed"]) as (server, ready, covered, to_front):
            model = provider or fake_model(task, ready)
            # Enough quota for a second look, so the free tier's wait falls between runs.
            await limiter.ready(2)
            opened = (desktop(model) if mode == "baseline" else
                      desktop_agent(model, live=True, cfg=InferConfig(early_calls=False), limiter=limiter))
            async with opened as up:
                state = up[0] if mode == "baseline" else up
                state.covered_by, events = covered, state.events
                try:
                    await to_front()
                    if mode == "baseline":
                        from .win import WindowsInput
                        screen = up[1]
                        async with asyncio.timeout(10):
                            while not page_visible((await screen.capture()).image, ready):
                                await asyncio.sleep(0.05)
                        began = time.perf_counter()
                        async with asyncio.timeout(30):
                            await run_baseline(state, model, WindowsInput(), screen.capture, task.say, limiter)
                    else:
                        await until(lambda: state.frame and page_visible(state.frame.image, ready))
                        began = time.perf_counter()
                        state.set_instruction(task.say, True)
                        await until(lambda: state.killed or state.finished_version == state.intent_version, 30)
                    await asyncio.sleep(0.3)  # a late or second click must still count
                finally:
                    clicks = server.of(page_run, "click")
                    result["invalid"] = next((e["covered_by"] for e in events if e["event"] == "wrong_screen"), "")
                    result["killed"] = state.killed and not result["invalid"]
                    state.log("page_saw", clicks=clicks)
    except (Exception, SystemExit) as e:
        result["error"] = repr(e)
    return {**result, **judge(task, clicks, began), **cost(events)}, events


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["mock", "groq", "gemini"], default="mock")
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--runs", type=int, default=2, help="per task, for each of the two")
    a = p.parse_args()
    load_keys(ROOT)
    provider = None if a.model == "mock" else make_provider(a.model)
    limiter = RateLimiter(2.8 if provider else 1000)
    folder = ROOT / "runs" / f"bench-{a.model}-{time.strftime('%m%d-%H%M%S')}"
    folder.mkdir(parents=True)
    results = []
    print(f"{KILL_KEY} stops everything. Please leave the mouse alone.")
    try:
        for task in a.tasks:
            for run in range(1, a.runs + 1):
                # Swap who goes first, so neither always gets the warmer connection.
                for mode in ("baseline", "agent") if run % 2 else ("agent", "baseline"):
                    for attempt in (1, 2):  # an invalid run is repeated once
                        r, events = await one_run(mode, task, run, provider, limiter)
                        results.append(r)
                        # Saved after every run, so stopping early loses nothing.
                        (folder / f"{task}-{run}-{mode}-try{attempt}.jsonl").write_text(
                            "".join(json.dumps(e) + "\n" for e in [{"event": "result", **r}, *events]),
                            encoding="utf-8")
                        verdict = "INVALID" if r["invalid"] else "ok" if r["success"] else "FAILED"
                        print(f"  {task} {run} {mode}: {verdict}, {r['first_ms']} ms, "
                              f"clicked {r['clicked']} {r['invalid']}{r['error']}", flush=True)
                        if r["killed"]:
                            print("stopped early")
                            return
                        if not r["invalid"]:
                            break
    finally:
        if provider:
            await provider.aclose()
        if results:
            print(summary(results))
            print("logs:", folder)


if __name__ == "__main__":
    asyncio.run(main())
