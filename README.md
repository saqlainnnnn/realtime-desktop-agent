# Real-time desktop agent

**Talk to your PC, and it clicks and types for you.** Say *"Click Blue... no wait, click Green"* and it clicks Green.

Built for the **Scogo AI** internship challenge.

Most agents work in a line: listen, take a screenshot, wait for the whole answer, act. By then the button may have moved, or you may have changed your mind. This one **watches, listens, thinks and acts at the same time**, and checks that every click is still right before making it.

## Results

Same AI model (`qwen/qwen3.8-27b` on Groq), same voice recordings, same screens:

| Benchmark | Baseline | This agent |
|---|---|---|
| **Full 5-task suite (3 rounds)** | 9 of 15 (6 wrong clicks) | **14 of 15** (1 wrong click) |
| **Moving target (`240 px/s`, 3 rounds)** | ❌ 0/3 (3 wrong clicks) | **✅ 3/3, median 838 ms** (all <1 s, 1 call/run) |
| **Multi-step form vs `one-action` loop** | 2,733 ms (4 calls, 4,993 tokens) | **1,392 ms** (1 call, 1,239 tokens, `0 ms` marks/encode) |
| **Interrupting popup (3 rounds)** | ❌ 0/3 (3 wrong clicks) | **✅ 3/3** (0 wrong clicks) |
| **Changed instruction (3 rounds)** | ❌ 0/3 (3 wrong clicks) | **⚠️ 2/3, median 796 ms** |

- **Speed:** under 1 second on static (`775 ms`), moving (`838 ms`), and changed-instruction (`796 ms`) tasks; ~2x faster and 4x fewer tokens than a traditional screenshot-per-action loop on multi-step forms.
- **Where it wins:** moving buttons, popups mid-inference, changed instructions, and multi-step forms.
- **Real Windows apps:** uses Windows UI Automation (`UIAutomationCore.dll`) with OpenCV pixel fallback and non-overlapping Set-of-Mark tags.

## Read more

| | |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | How it works, with a diagram |
| [BENCHMARKS.md](BENCHMARKS.md) | The final results, how we tested, and the weak spots |
| [HISTORY.md](benchmarks/HISTORY.md) | Every earlier test run, including the ones we lost, and what we fixed |

## Try it

**You need** Windows 10 or 11, Python 3.11+, Google Chrome (or Microsoft Edge, or set `RTAGENT_CHROME`), a microphone, and API keys from [Groq](https://console.groq.com) or [Google AI Studio](https://aistudio.google.com) plus [Smallest AI](https://smallest.ai).

**1. Install.** In PowerShell, from the project folder:

```powershell
python -m venv .venv
.venv\Scripts\pip install -e ".[windows]"
```

**2. Add your keys** in a new file named `.env`:

```
GROQ_API_KEY=your-key        # or GEMINI_API_KEY=your-key
SMALLEST_API_KEY=your-key
```

**3. Run the demo.** It opens a full-screen test page with live captions. Wait for *"Listening"*, then say *"Click the Archive button"*.

```powershell
.venv\Scripts\python -m rtagent.demo static                 # Groq (default)
.venv\Scripts\python -m rtagent.demo popup --model gemini   # Gemini 3.1 Flash-Lite
```

Other demo pages: `form`, `moving`, `popup`, `changed`, `files`. Pass `--no-captions` to hide captions, `--beep` if wearing headphones, or `--calls-per-min` to adjust rate limits (`gemini` defaults to `30/min` with speculative early calls enabled).

**On your real screen:**

```powershell
.venv\Scripts\python -m rtagent groq --voice          # practice: only shows what it would do
.venv\Scripts\python -m rtagent groq --voice --live   # really clicks and types
```

## Stay safe

- **Ctrl+Alt+Q** stops everything.
- **Send, delete and pay** ask first: F8 for yes, F9 for no.
- **Close private windows.** Screenshots go to Groq, and microphone audio goes to Smallest AI.

## For developers

```
uv sync
uv run pytest
```

The 129 tests need no keys, no screen and no Windows. To run the benchmark yourself, see the notes at the top of [bench.py](src/rtagent/bench.py).
