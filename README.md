# Real-time desktop agent

**Talk to your PC, and it clicks and types for you.** Say *"Click Blue... no wait, click Green"* and it clicks Green.

Built for the **Scogo AI** internship challenge.

Most agents work in a line: listen, take a screenshot, wait for the whole answer, act. By then the button may have moved, or you may have changed your mind. This one **watches, listens, thinks and acts at the same time**, and checks that every click is still right before making it.

## Results

Same AI model, same voice recordings, same screens. 3 runs of 5 tasks:

| | Normal agent | This agent |
|---|---|---|
| **Tasks done correctly** | 9 of 15 | **14 of 15** |
| **Wrong clicks** | 6 | **1** |

- **Speed:** its first correct action usually came less than 1 second after the end of speech.
- **Where it wins:** popups and changed instructions. The normal agent failed those every time.
- **Where it doesn't:** on simple tasks, the test is too small to say which one is faster.

## Read more

| | |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | How it works, with a diagram |
| [BENCHMARKS.md](BENCHMARKS.md) | The final results, how we tested, and the weak spots |
| [HISTORY.md](benchmarks/HISTORY.md) | Every earlier test run, including the ones we lost, and what we fixed |

## Try it

**You need** Windows 10 or 11, Python 3.11+, Google Chrome (or Microsoft Edge, or set `RTAGENT_CHROME`), a microphone, and API keys from [Groq](https://console.groq.com) and [Smallest AI](https://smallest.ai).

**1. Install.** In PowerShell, from the project folder:

```powershell
python -m venv .venv
.venv\Scripts\pip install -e ".[windows]"
```

**2. Add your keys** in a new file named `.env`:

```
GROQ_API_KEY=your-key
SMALLEST_API_KEY=your-key
```

**3. Run the demo.** It opens a full-screen test page with live captions. Wait for *"Listening"*, then say *"Click the Archive button"*.

```powershell
.venv\Scripts\python -m rtagent.demo static
```

Other demo pages: `form`, `moving`, `popup`, `changed`, `files`. Pass `--calls-per-min 30` (or set `GROQ_CALLS_PER_MIN=30` in `.env`) if using a paid Groq tier, `--no-captions` to hide captions, or `--beep` if wearing headphones.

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

The 113 tests need no keys, no screen and no Windows. To run the benchmark yourself, see the notes at the top of [bench.py](src/rtagent/bench.py).
