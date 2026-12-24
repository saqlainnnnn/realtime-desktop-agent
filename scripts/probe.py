"""The first real-model test: is a model fast and accurate enough to build on?

Sends screenshots of the local test pages (headless browser, never the real
screen) and measures first token, first complete command, and whether the click
would land on the right button. Each case is one API call.

    python scripts/probe.py groq --calls 20
    python scripts/probe.py --shots-only      # no API calls
"""
import argparse
import asyncio
import json
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rtagent.cloud import load_keys, make_provider  # noqa: E402
from rtagent.commands import Frame, InvalidCommand, JsonlBuffer, parse_command  # noqa: E402
from rtagent.marks import annotate  # noqa: E402
from rtagent.pageserver import PageServer  # noqa: E402
from rtagent.provider import InferRequest, Stage, Usage  # noqa: E402

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
CASES = [  # page, spoken instruction, correct first target, page options
    ("static", "Click the Archive button", "Archive", {}),
    ("static", "Open settings", "Settings", {}),
    ("form", "Set the name to Asha Rao, the email to asha@example.com, the city to Pune, "
             "then click Save", "name", {}),
    ("popup", "Click Continue", "Close", {"popup": "now"}),
    ("changed", "Click Blue, no wait, click Green", "Green", {}),
]


def shoot(server, i, folder):
    task, text, target, extra = CASES[i % len(CASES)]
    run, png = f"probe{i}", Path(folder) / f"{i}.png"
    subprocess.run(
        [CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
         f"--user-data-dir={Path(folder) / f'profile{i}'}", "--window-size=1920,1080",
         "--virtual-time-budget=1500", f"--screenshot={png}",
         server.page(task, run, 100 + i, **extra)],
        check=True, capture_output=True, timeout=60)
    image, ready = cv2.imread(str(png)), server.of(run, "ready")
    if image is None or not ready:
        raise RuntimeError(f"no screenshot or page report for case {i}")
    return {"task": task, "text": text, "target": target, "image": image,
            "rect": ready[0]["rects"][target], "dpr": ready[0]["dpr"]}


async def ask(provider, i, case):
    frame = Frame(i, 0.0, case["image"])
    r = {"task": case["task"], "ok": False}
    buffer, lines, t0 = JsonlBuffer(), [], time.perf_counter()
    view, marks = annotate(frame.image)
    r["marks"] = time.perf_counter() - t0
    try:
        async for item in provider.stream(InferRequest(i, frame, case["text"], True, view=view)):
            now = time.perf_counter() - t0
            if isinstance(item, Usage):
                r["tokens"] = [item.input_tokens, item.output_tokens, item.cached_tokens]
            elif isinstance(item, Stage):
                r[item.name] = item.seconds
            else:
                r.setdefault("first_token", now)
                new = buffer.feed(item)
                if new:
                    r.setdefault("first_command", now)
                lines += new
        lines += buffer.close()
        r["total"] = time.perf_counter() - t0
        r.setdefault("first_command", r["total"])
        r["reply"] = lines
        c = parse_command(lines[0], frame, 1, i, marks) if lines else None
        if c and c.x is not None:
            x, y, w, h = (v * case["dpr"] for v in case["rect"])
            r["ok"] = x <= c.x < x + w and y <= c.y < y + h
            r["off_px"] = [round(c.x - x - w / 2), round(c.y - y - h / 2)]
    except InvalidCommand as e:
        r["error"] = str(e)
    except Exception as e:
        r["error"] = repr(e)
        r["failed_call"] = True
    return r


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("provider", nargs="?", choices=["groq", "gemini"], default="groq")
    p.add_argument("--model")
    p.add_argument("--calls", type=int, default=20)
    p.add_argument("--gap", type=float, default=21, help="seconds between calls (Groq counts about 2,400 tokens a call)")
    p.add_argument("--shots-only", action="store_true")
    a = p.parse_args()
    out = ROOT / "runs" / f"probe-{a.provider}-{time.strftime('%m%d-%H%M%S')}"
    if not a.shots_only:
        load_keys(ROOT)
        provider = make_provider(a.provider, model=a.model)  # fail on a missing key first
    server = PageServer()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        with ThreadPoolExecutor(3) as pool:
            cases = list(pool.map(lambda i: shoot(server, i, tmp), range(a.calls)))
    out.mkdir(parents=True)
    if a.shots_only:
        for i, c in enumerate(cases):
            x, y, w, h = (round(v * c["dpr"]) for v in c["rect"])
            cv2.rectangle(c["image"], (x, y), (x + w, y + h), (0, 0, 255), 3)
            cv2.imwrite(str(out / f"{i}-{c['task']}.jpg"), c["image"])
        print("saved", len(cases), "screenshots to", out)
        return
    results = []
    for i, case in enumerate(cases):
        if i:
            await asyncio.sleep(a.gap)
        r = await ask(provider, i, case)
        results.append(r)
        print(i, r["task"], "OK  " if r["ok"] else "MISS",
              *(f"{k}={r[k] * 1000:.0f}ms" for k in ("first_token", "first_command", "total") if k in r),
              r.get("off_px", ""), r.get("error", ""), flush=True)
        if r.get("failed_call") and all(x.get("failed_call") for x in results[-2:]) and i:
            print("Two failed calls in a row, stopping to save quota.")
            break
    (out / "results.json").write_text(json.dumps({"model": provider.name, "results": results}, indent=1))
    good = [r for r in results if not r.get("failed_call")]
    print(f"\n{provider.name}: {sum(r['ok'] for r in good)}/{len(good)} correct first targets, "
          f"{len(results) - len(good)} failed calls")
    for k in ("marks", "encode", "headers", "first_token", "first_command", "total"):
        v = sorted(r[k] for r in good if k in r)
        if v:
            print(f"  {k:14} median {statistics.median(v) * 1000:5.0f} ms   range {v[0] * 1000:.0f}-{v[-1] * 1000:.0f}")
    print("raw results:", out / "results.json")
    await provider.aclose()


if __name__ == "__main__":
    asyncio.run(main())
