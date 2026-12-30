# Benchmarks

**Same AI model (`qwen/qwen3.8-27b` on Groq), same prompt, same voice recordings, same screens. The only difference is agent architecture.**

## Headline Results

### 1. Full 5-task suite (Dec 24, 3 rounds each, batched baseline vs agent)

| | Sequential baseline (batched) | Our agent |
|---|---|---|
| **Tasks done correctly** | 9 of 15 | **14 of 15** |
| **Wrong clicks** | 6 | **1** |

| Task | Baseline (batched) | Our agent |
|---|---|---|
| **Static:** *"Click the Archive button"* | ✅ 3/3, 946 ms | ✅ 3/3, **775 ms** |
| **Form:** *"Set the name to Asha, the city to Pune, then click Save"* | ✅ 3/3, **869 ms** | ✅ 3/3, 966 ms |
| **Moving (`80 px/s`):** *"Click Start"* | ✅ 3/3, 1,034 ms | ✅ 3/3, **842 ms** |
| **Popup:** *"Click Continue"*, popup covers target mid-inference | ❌ 0/3 (3 wrong) | ✅ 3/3, 1,650 ms \* |
| **Changed:** *"Click Blue... no wait, click Green"* | ❌ 0/3 (3 wrong) | ⚠️ 2/3, **796 ms** |

\* Excludes ~21 s waiting for Groq's free-tier rate limit (`2.2 calls/min`; popup needs 3 calls). Raw logs: [bench-groq-1224-142912](benchmarks/raw/bench-groq-1224-142912).

### 2. Follow-up validation after architecture fixes (Dec 30)

The Dec 24 suite had two gaps we called out honestly: (1) `moving` at `80 px/s` was slow enough that even a blind baseline still clipped the trailing edge of the 150 px button, and (2) the traditional **one-action-per-screenshot** sequential loop (`capture → infer → act → repeat`) was not run on `form`. After speeding `moving` up to `240 px/s`, adding background frame prep (`marks` + `encode` off the critical path), and tightening the `done` rule:

| Task | Design | Succeeded | Wrong clicks | First correct action | Whole task | Calls / Tokens in |
|---|---|---:|---:|---:|---:|---:|
| **Moving (`240 px/s`)** | Baseline | ❌ 0/3 | 3 | — | — | 3 calls / 3,675 |
| **Moving (`240 px/s`)** | **Our agent** | **✅ 3/3** | **0** | **838 ms** (734–899) | **838 ms** (734–899) | **3 calls / 3,675** |
| **Form** | Traditional `one-action` baseline | ✅ 2/2 | 0 | 1,619 ms (1,551–1,687) | **2,733 ms** (2,634–2,832) \* | 4 calls / 4,993 |
| **Form** | Batched baseline | ✅ 2/2 | 0 | 1,306 ms (939–1,673) | 1,330 ms (964–1,697) | 1 call / 1,239 |
| **Form** | **Our agent** | **✅ 2/2** | **0** | 1,338 ms (1,142–1,535) | **1,392 ms** (1,215–1,570) | **1 call / 1,239** |

\* Excludes 20.0 s of free-tier rate-limit wait before the 3rd call. Raw logs: [bench-groq-1230-221812](benchmarks/raw/bench-groq-1230-221812) (`moving`) and [bench-groq-1230-212406](benchmarks/raw/bench-groq-1230-212406) (`form`).

## Key Findings

1. **Dynamic UI & mid-flight changes are where decoupling wins decisively.**
   - **Moving target (`240 px/s`):** blind baseline goes **0/3** (3 wrong clicks); our agent relocates via `check_target()` and goes **3/3 in 734–899 ms** (all under 1 s, **1 call/run**, identical token cost to the failing baseline).
   - **Interrupting popup:** baseline goes **0/3** (clicks the popup backdrop every time); our agent catches `target_lost`, invalidates the stale plan, closes the popup, and finishes **3/3**.
   - **Changed instruction:** baseline goes **0/3** (clicks Blue, then Green); our agent holds clicks while speaking and gets **2/3** in **796 ms**. (The 1 failure happened when the speaker paused ~0.7 s after *"Click Blue"* and the click landed 7 ms before speech resumed.)
2. **Against the true traditional loop (`one-action`), streaming multi-action execution cuts latency in half and cost by 4x.**
   On the 3-step `form` task, the traditional `capture → infer → act → repeat` baseline took **2,733 ms** across **4 model calls (4,993 input tokens)** vs **1,392 ms** and **1 call (1,239 input tokens)** for our agent.
3. **Background frame prep eliminates image-prep overhead on the critical path.**
   In the Dec 30 `form` runs, pre-annotating and JPEG-encoding in `_prepare_frames()` dropped critical-path `marks` from **15–44 ms → 0 ms** and `encode` from **4–5 ms → 0 ms**.
4. **On single-call static tasks, provider jitter dominates the architecture delta.**
   Groq's server-side `headers` latency varies by 200–700 ms between sessions (e.g., 170–260 ms on Dec 24 vs 465–953 ms during the Dec 30 `form` window), which is larger than the ~40–80 ms saved by streaming JSONL on a 1–3 command reply.
5. **Prompt caching observed at `0` cached tokens.**
   Every `usage` record in the raw logs reported `cached_tokens: 0`—our ~350-token system prompt is below typical 1,024-token automatic prefix-cache thresholds on Groq, and each call sends a new screenshot.

## Where the Time Goes

Typical `<1 s` run (Dec 24 non-popup median vs Dec 30 background-prepared `form`):

| Step | Dec 24 (on-demand prep) | Dec 30 (`_prepare_frames` hit) |
|---|---:|---:|
| End-of-speech detection + STT finalization | 386 ms | 390 ms |
| Marks + JPEG encoding on critical path | 20 ms | **0 ms** |
| Waiting for Groq's first token | 332 ms | 617–980 ms (session jitter) |
| First token → action execution | 50 ms | 87–118 ms |

STT endpointing + model TTFT account for >90% of wall-clock latency; our local pipeline overhead is ~10–15 ms (or 0 ms for pre-prepared frames).

## Cost (Groq List Price, Dec 24 15-Run Suite)

| | Baseline (batched) | Our agent |
|---|---|---|
| Model calls in 15 runs | 18 | 25 |
| List price per run | \$0.0013 | \$0.0017 |

All Groq runs were executed on the free plan (\$0 spent). Three cancelled popup calls on the agent did not emit `usage` events and are estimated using typical call token counts.

## Methodology & Caveats

- **Independent ground truth:** the test page ([index.html](src/rtagent/pages/index.html)) posts every `mousedown`, `input`, and `popup_shown` event to [pageserver.py](src/rtagent/pageserver.py); the agent never scores itself.
- **Fair pairing:** designs alternate who runs first on identical random button layouts (`seed = 1000 + run`) and identical pre-recorded WAV clips played through the same live Smallest AI WebSocket.
- **Code-locked resumability:** [bench.py](src/rtagent/bench.py) hashes `src/rtagent/**/*.{py,html}` into `about.json` and refuses to mix runs from different code versions.
- **Limitations to keep in mind:**
  - Small sample size (3 rounds per task in the full suite, 2–3 in the follow-up), single speaker, local test pages.
  - `popup` is deliberately timed to appear mid-inference to stress-test staleness handling, not to model popup frequency in the wild.
  - Two pauses in the `form` audio clip were trimmed so it reads as one continuous instruction.
  - Free-tier Groq (`2.2 calls/min`) forced `early_calls=False` in benchmarks; speculative inference during speech (`--early-calls`) is implemented and unit-tested, and activates automatically when `calls_per_min >= 10`.

<details>
<summary><b>Dec 24 full suite — all times and ranges (bench-groq-1224-142912)</b></summary>

| Task | Design | Succeeded | Wrong clicks | First correct action | Whole task | Free-tier wait removed |
|---|---|---:|---:|---|---|---|
| Static | Baseline | 3/3 | 0 | 946 ms (763 to 1,234) | 946 ms (763 to 1,234) | none |
| Static | Agent | 3/3 | 0 | 775 ms (685 to 803) | 775 ms (685 to 803) | none |
| Form | Baseline | 3/3 | 0 | 855 ms (849 to 1,179) | 869 ms (866 to 1,197) | none |
| Form | Agent | 3/3 | 0 | 887 ms (827 to 1,275) | 966 ms (855 to 1,337) | none |
| Moving (`80 px/s`) | Baseline | 3/3 | 0 | 1,034 ms (915 to 1,150) | 1,034 ms (915 to 1,150) | none |
| Moving (`80 px/s`) | Agent | 3/3 | 0 | 842 ms (824 to 1,143) | 842 ms (824 to 1,143) | none |
| Popup | Baseline | 0/3 | 3 | | | none |
| Popup | Agent | 3/3 | 0 | 1,167 ms (1,073 to 2,141) | 1,650 ms (1,583 to 2,846) | 20.9 s in 3 run(s) |
| Changed | Baseline | 0/3 | 3 | 871 ms (793 to 884) | | none |
| Changed | Agent | 2/3 | 1 | 794 ms (772 to 799) | 796 ms (794 to 799) | none |

</details>

**More:** [Dec 24 raw logs](benchmarks/raw/bench-groq-1224-142912) · [Dec 30 moving logs](benchmarks/raw/bench-groq-1230-221812) · [Dec 30 form/one-action logs](benchmarks/raw/bench-groq-1230-212406) · [earlier development runs & failures](benchmarks/HISTORY.md) · [architecture](ARCHITECTURE.md)
