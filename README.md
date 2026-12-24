# realtime-desktop-agent

A voice-controlled computer-use agent for Windows. You speak, and it clicks and types on your real screen. The goal is under one second from the end of speech to the first correct click or keystroke.

Most agents work in sequence: screenshot, wait for the full reply, act, repeat. This one runs four loops at once:

- **observe** keeps only the latest changed frame
- **listen** turns speech into an instruction that can change mid-sentence
- **infer** streams commands from the model, and cancels when the instruction changes
- **execute** checks that each target is still where the model saw it, then acts

[ARCHITECTURE.md](ARCHITECTURE.md) explains how it works, why, and where it falls short.

## Results

The final benchmark has not been run yet.

[BENCHMARKS.md](BENCHMARKS.md) has every development run so far, including the failures, with the raw logs.

## How the benchmark works

Both designs use the same model (Qwen 3.8 27B on Groq), prompt, numbered screenshots, speech service, voice recordings and page layouts. They take turns going first.

| Design | What it does |
|---|---|
| **Baseline** | Waits for the whole instruction, takes a screenshot, waits for the whole reply, runs every command. Finishes one instruction before taking the next. |
| **One-action baseline** | The same, but takes a new screenshot after every action. Form task only. |
| **Agent** | The four loops above. |

| Task | You say | What makes it hard |
|---|---|---|
| Static | "Click the Archive button" | Nothing: this is plain speed |
| Form | "Set the name to Asha, the city to Pune, then click Save" | Several actions in one reply |
| Moving | "Click Start" | The button slides at 80 pixels a second |
| Popup | "Click Continue" | A popup covers the button 0.5 s after the voice ends, while the model is thinking |
| Changed | "Click Blue ... no wait, click Green" | The instruction changes after a pause |

- **The clock** starts when the voice in the recording ends and stops when the page itself sees the first correct click or letter. Pointer movement does not count.
- **Success and wrong clicks** come from the page's own events, never from the agent. Failed runs are kept.
- **Free-tier waits** are not counted as speed. A run held up by the limit still counts for success, but not for timing. The one-action baseline makes several calls per run, so its waits are subtracted instead.
- **Invalid runs:** if another window covers the page, the run is logged as invalid and repeated once, for either design.
- **Recordings:** one speaker. They are trimmed to remove silence and a stray noise, and two pauses in the form sentence are shortened to 0.2 s so it stays one instruction.
- **Popup timing** was chosen so that the popup lands after both designs have taken their screenshot. It tests that case on purpose, and says nothing about how often it happens in real use.

## Set up

Needs Windows 10 or 11, Python 3.11, Google Chrome for the test pages, and free API keys from [Groq](https://console.groq.com) and [Smallest AI](https://smallest.ai).

The agent runs on Windows Python. In PowerShell, from the project folder:

```powershell
python -m venv .venv
.venv\Scripts\pip install numpy opencv-python-headless dxcam==0.3.0 "httpx[http2]" websockets sounddevice
$env:PYTHONPATH = "src"
```

Create a file named `.env` in the project folder:

```
GROQ_API_KEY=...
SMALLEST_API_KEY=...
```

## Try it

```powershell
.venv\Scripts\python -m rtagent.demo static    # a full-screen test page, with your voice
.venv\Scripts\python -m rtagent groq --voice   # your real screen, dry run: shows what it would do
.venv\Scripts\python -m rtagent groq --voice --live
```

`Ctrl+Alt+Q` stops everything. Risky actions such as delete or send wait for `F8` (yes) or `F9` (no). The other demo pages are `form`, `moving`, `changed` and `files`.

**Privacy:** screenshots go to Groq and microphone audio goes to Smallest AI. Close private windows first.

## Run the benchmark and the tests

```powershell
.venv\Scripts\python -m rtagent.bench                        # fake model, checks the benchmark itself
.venv\Scripts\python -m rtagent.bench --model groq --runs 5  # real numbers
```

The benchmark needs your own recordings, `runs/clips/1.wav` to `5.wav`, one per task in the order above. Make them with `python -m rtagent.record 1`, and set where each voice starts and ends in `TASKS` in [bench.py](src/rtagent/bench.py). Speech goes to Smallest AI even with the fake model.

The tests need no keys, screen or Windows:

```
uv sync
uv run pytest
```
