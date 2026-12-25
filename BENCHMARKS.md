# Benchmarks

Every benchmark so far, newest first, including the failures. The [README](README.md#how-the-benchmark-works) explains the tasks and the rules.

> **Final benchmark: in progress.** Everything below the next section is a development run on code that was still changing. Those runs are small and must not be added together or quoted as the result.

**How to read it**

- **Baseline** waits for the whole instruction, takes a screenshot, waits for the whole reply, then acts. **Agent** is this project. Both use the same model, prompt, voice and pages.
- **First action** is the time from the end of the voice to the first correct click or letter, as seen by the page. **Whole task** ends at the last correct click.
- **Fake model** runs always give the right answer after about 0.3 s. They test our code, not the AI, and are never mixed with real ones.
- Machine: Windows 10 laptop, GTX 1650, 1920x1080 at 125% scaling. Model: Qwen 3.8 27B on Groq's free tier. Speech: Smallest AI Pulse.

## Final benchmark (in progress)

Real model, code version `42c796f70ae5`, frozen from here on. The plan is 5 rounds of all five tasks, plus one run of the one-action baseline on the form, spread over several sittings because of the free tier's daily limit. If the code has to change, this starts again and these runs move to the development section.

**After round 3 of 5:** the agent succeeded in 14 of 15 runs, the baseline in 9 of 15. Times are medians, with the range in brackets. "First correct action" also includes runs that failed for another reason.

| Task | Design | Succeeded | Wrong clicks | First correct action | Whole task | Free-tier wait taken out |
|---|---|---|---|---|---|---|
| Static | Baseline | 3/3 | 0 | 946 ms (763 to 1,234) | 946 ms (763 to 1,234) | none |
| Static | Agent | 3/3 | 0 | 775 ms (685 to 803) | 775 ms (685 to 803) | none |
| Form | Baseline | 3/3 | 0 | 855 ms (849 to 1,179) | 869 ms (866 to 1,197) | none |
| Form | Agent | 3/3 | 0 | 887 ms (827 to 1,275) | 966 ms (855 to 1,337) | none |
| Moving | Baseline | 3/3 | 0 | 1,034 ms (915 to 1,150) | 1,034 ms (915 to 1,150) | none |
| Moving | Agent | 3/3 | 0 | 842 ms (824 to 1,143) | 842 ms (824 to 1,143) | none |
| Popup | Baseline | 0/3 | 3 |  |  | none |
| Popup | Agent | 3/3 | 0 | 1,167 ms (1,073 to 2,141) | 1,650 ms (1,583 to 2,846) | 20.9 s in 3 run(s) |
| Changed | Baseline | 0/3 | 3 | 871 ms (793 to 884) |  | none |
| Changed | Agent | 2/3 | 1 | 794 ms (772 to 799) | 796 ms (794 to 799) | none |

**About the waits:** the free tier allows about 2 calls a minute and the popup takes the agent 3, so it always has to wait before the last one. That wait is taken out of the time and shown in its own column. The run really took 22.8 s. This rule was set after this first run and before any other, and applies to every task and design. Runs with a refused call count for success but are not timed.

**The agent's one failure (changed, round 3).** The speaker says "Click Blue", pauses for about 0.7 s, then says "no wait, click Green". The agent heard "Click Blue", asked the model and clicked Blue 7 ms before it noticed the speaker had started again. In rounds 1 and 2 the model's answer was a little slower, so the new words came first and Blue was never clicked. In other words, a pause longer than the agent's reaction time, roughly 0.7 s, is taken as the end of the instruction. It then still clicked Green, but the wrong click counts as a failure. We did not change anything: waiting longer would slow down every command.

**What moves the times**

- How long Groq takes to start answering: 176 to 918 ms from call to call, for both designs. That is larger than the difference between them, so small gaps in the table mean little.
- Popup: the agent always needs a second look, because the popup covers the first target.
- Changed: the baseline's time is its click on Green, after it had already clicked Blue.

Raw logs: [bench-groq-1224-142912](benchmarks/raw/bench-groq-1224-142912)

## Development runs: real model

### 24 Dec, 12:02: popup after the fix, 1 run each

| Design | Result | What happened |
|---|---|---|
| Baseline | ❌ | Clicked the popup's empty area |
| Agent | Invalid | The free tier's daily limit refused its first call, so the fix is still untested |

Each call turned out to use about 3,200 tokens of the 200,000 a day, although Groq reports about 1,200. That allows about 60 calls a day, so the final benchmark has to be spread over several sittings. It now runs in whole rounds and can be resumed, but only on exactly the same code.

Raw logs: [bench-groq-1224-120252](benchmarks/raw/bench-groq-1224-120252)

### 24 Dec, 11:12: all five tasks, recorded voice, 1 run each

The agent did worse than the baseline: 2 of 5 tasks against 3 of 5.

| Task | Design | Result | First action | Whole task | What happened |
|---|---|---|---|---|---|
| Static | Baseline | ✅ | 730 ms | 730 ms | |
| Static | Agent | ✅ | 967 ms | 967 ms | The model's reply was slower this time |
| Form | Baseline | ✅ | 1,011 ms | 1,024 ms | |
| Form | Agent | ✅ | 762 ms | 790 ms | |
| Form | One-action baseline | ❌ | 883 ms | | Refused by the free tier, and did not retry |
| Moving | Baseline | ✅ | 837 ms | 837 ms | |
| Moving | Agent | ❌ | | | Our bug: took the moved button for a different one |
| Popup | Baseline | ❌ | | | Clicked the popup's empty area |
| Popup | Agent | ❌ | | | Noticed the popup, but the model said "done" instead of closing it |
| Changed | Baseline | ❌ | 840 ms | | Clicked Blue, then Green |
| Changed | Agent | ❌ | | | The free tier's daily limit ran out |

**Changed because of this run**

- The moved-button check now allows for text being redrawn slightly differently at each position.
- The model is told which target was lost, and that a popup may cover it. Confirmed at 14:29, see the final benchmark.
- Both designs retry a refused call in the same way.
- Waiting for the free tier now happens before the page opens.

Raw logs: [bench-groq-1224-111254](benchmarks/raw/bench-groq-1224-111254)

### 24 Dec, 10:44 and 10:45: static task, typed instruction

No speech in these times, so they cannot be compared with the table above.

| Pair | Baseline | Agent |
|---|---|---|
| 1 | ✅ 465 ms | ✅ 452 ms |
| 2 | ✅ 1,366 ms | ✅ 312 ms |

In pair 2 Groq took 1,174 ms to start answering the baseline, against 167 to 280 ms in the other runs, so that gap says nothing about the designs. One more agent run was invalid: the Windows taskbar covered the page and nothing was sent.

Raw logs: [bench-groq-1224-104404](benchmarks/raw/bench-groq-1224-104404), [bench-groq-1224-104527](benchmarks/raw/bench-groq-1224-104527)

## Development runs: fake model

### 24 Dec, 11:56: moving button after speeding up the check, 3 runs each

| Design | Succeeded | First action (median, all) |
|---|---|---|
| Baseline | 3/3 | 765 ms (805, 765, 752) |
| Agent | 3/3 | 725 ms (715, 735, 725) |

From receiving the command to clicking, the agent now takes 9 to 17 ms. In the 11:44 run it took 64 to 186 ms.

Raw logs: [bench-mock-1224-115644](benchmarks/raw/bench-mock-1224-115644)

### 24 Dec, 11:44: moving and popup after the fixes, 3 runs each

| Task | Design | Succeeded | First action (median) | Whole task (median) |
|---|---|---|---|---|
| Moving | Baseline | 3/3 | 738 ms | 738 ms |
| Moving | Agent | 3/3 | 879 ms | 879 ms |
| Popup | Baseline | 0/3 | | |
| Popup | Agent | 3/3 | 1,026 ms | 1,447 ms |

The agent is slower on the moving button because it checks where the button went before it clicks. The search was then sped up, see 11:56 above.

Raw logs: [bench-mock-1224-114420](benchmarks/raw/bench-mock-1224-114420)

### 24 Dec, 11:10: all five tasks, 1 run each

| Task | Baseline, whole task | Agent, whole task |
|---|---|---|
| Static | ✅ 728 ms | ✅ 700 ms |
| Form | ✅ 882 ms (one-action: ✅ 1,828 ms) | ✅ 790 ms |
| Moving | ✅ 733 ms | ✅ 758 ms |
| Popup | ❌ clicked the popup's empty area | ✅ 1,444 ms |
| Changed | ❌ clicked Blue, then Green | ✅ 723 ms |

This passed where the real run two minutes later failed. A fake model cannot show how a real one misreads a page, and this run happened to miss the moving-button bug.

Raw logs: [bench-mock-1224-111003](benchmarks/raw/bench-mock-1224-111003)

### 24 Dec, 08:20 and 10:43: static task, typed instruction

| | Baseline | Agent |
|---|---|---|
| 08:20 | ✅ 400, 392 ms | ✅ 335, 336 ms |
| 10:43 | ✅ 396, 400 ms | ✅ 340, 332 ms |

Raw logs: [bench-mock-1224-082058](benchmarks/raw/bench-mock-1224-082058), [bench-mock-1224-104319](benchmarks/raw/bench-mock-1224-104319)

## Where the time goes

From the real 11:12 run, for the task that worked for both designs with the most to do (form, 1 run each):

| Step | Baseline | Agent |
|---|---|---|
| Hearing the last words | 397 ms | 393 ms |
| Taking the screenshot | 5 ms | already taken |
| Numbering the buttons and packing the picture | 17 ms | 17 ms |
| Until Groq starts to answer | 172 ms | 175 ms |
| Until the first word of the reply | 184 ms | 84 ms |
| From the first word to the first action | 202 ms | 62 ms |

Not waiting for the end of the reply saves about 140 ms here. The difference in the row above it is chance: both designs do the same work there. Hearing is the largest part, and both designs pay for it.

## Choosing the model

Pictures of the test pages, no mouse and no voice. "Correct" means the first command hit the right target.

| Model | How it points | Correct | First command (median, range) |
|---|---|---|---|
| Qwen 3.8 27B, Groq | Coordinates | 1/20 | 358 ms, 256 to 576 |
| Gemini 3.5 Flash-Lite | Coordinates | 19/20 | 1,441 ms, 732 to 4,507 |
| Qwen 3.8 27B, Groq | Coordinates, three other formats | 1/9 (6 more calls refused by the free tier) | |
| **Qwen 3.8 27B, Groq** | **Numbered buttons** | **4/5** | **429 ms, 294 to 550** |

Numbered buttons made the fast model usable. The one miss was the popup.

**Misheard sentences.** Five garbled transcripts, one try each: 4 of 5 correct. The miss was "Clegg Blue on on No. Clay Green.", a real transcript of "Click Blue, no wait, click Green".

Raw data: [model-tests](benchmarks/raw/model-tests)

## Live voice demos

Someone speaking into the microphone, real model, not compared with the baseline.

| Said | Result |
|---|---|
| "Click the Archive button" | ✅ 811 ms |
| "Click the Export button" | ✅ 663 ms |
| "Click the Profile button" | ❌ free tier limit, never answered |
| "Click Blue, no wait, click Green" | ❌ clicked Blue, then Green (misheard) |

Two earlier demos failed. In the first, another window covered the test page. In the second, "Click" was heard as "Cliff" and acted on. Both led to fixes. These logs are not published.
