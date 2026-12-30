"""Turns a benchmark folder into the tables for BENCHMARKS.md, from its raw logs.

Kept outside src/rtagent on purpose: the benchmark refuses to resume if that code changes.

    python scripts/report.py runs/bench-groq-1224-142912
"""
import json
import statistics
import sys
from pathlib import Path

NAMES = {"baseline": "Baseline", "agent": "Agent", "one-action": "One-action baseline"}


def load(folder: Path) -> list[dict]:
    """One row per run. A wait counts against the first action only if it came before it."""
    rows = []
    for path in sorted(folder.glob("*-try*.jsonl")):
        result, *events = map(json.loads, path.read_text(encoding="utf-8").splitlines())
        ended = next((e["voice_ended"] for e in events if e["event"] == "page_saw"), 0)
        first_at = ended + (result["first_ms"] or 0) / 1000
        task_at = ended + (result["task_ms"] or 0) / 1000
        waits = [(e["t"], e["quota_wait_s"] * 1000) for e in events if e["event"] == "call_start"]
        result["wait_first"] = round(sum(w for t, w in waits if t < first_at))
        result["wait_all"] = round(sum(w for t, w in waits if t < task_at))
        rows.append(result)
    return rows


def times(values: list[int]) -> str:
    if not values:
        return ""
    if len(values) == 1:
        return f"{values[0]:,} ms"
    return f"{statistics.median(values):,.0f} ms ({min(values):,} to {max(values):,})"


def table(rows: list[dict]) -> str:
    out = ["| Task | Design | Succeeded | Wrong clicks | First correct action | Whole task | Free-tier wait taken out |",
           "|---|---|---|---|---|---|---|"]
    order = list(dict.fromkeys(r["task"] for r in rows))
    for task in sorted(order, key=["static", "form", "moving", "popup", "changed"].index):
        for mode, name in NAMES.items():
            valid = [r for r in rows if (r["task"], r["mode"]) == (task, mode) and not r["invalid"] and not r["killed"]]
            if not valid:
                continue
            timed = [r for r in valid if not r["refused"]]  # a refused call also delays the retry
            first = [r["first_ms"] - r["wait_first"] for r in timed if r["first_ms"] is not None]
            whole = [r["task_ms"] - r["wait_all"] for r in timed if r["task_ms"] is not None]
            waits = [r["wait_all"] / 1000 for r in timed if r["task_ms"] is not None and r["wait_all"] >= 50]
            out.append(f"| {task.capitalize()} | {name} | {sum(r['success'] for r in valid)}/{len(valid)} | "
                       f"{sum(r['wrong_clicks'] for r in valid)} | {times(first)} | {times(whole)} | "
                       f"{f'{statistics.median(waits):.1f} s in {len(waits)} run(s)' if waits else 'none'} |")
    invalid = [r for r in rows if r["invalid"]]
    refused = [r for r in rows if r["refused"] and not r["invalid"]]
    out += [""] + [f"- {r['task']} {r['run']} {r['mode']}: invalid, {r['invalid']}" for r in invalid]
    out += [f"- {r['task']} {r['run']} {r['mode']}: scored but not timed, a call was refused" for r in refused]
    return "\n".join(out).strip()


if __name__ == "__main__":
    print(table(load(Path(sys.argv[1]))))
