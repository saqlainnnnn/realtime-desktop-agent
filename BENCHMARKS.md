# Benchmarks

**Same AI model, same voice recordings, same screens. The only difference is how the agent works.**

| | Normal agent (baseline) | Our agent |
|---|---|---|
| **Tasks done correctly** | 9 of 15 | **14 of 15** |
| **Wrong clicks** | 6 | **1** |

These are the final results. **Every earlier run, including the ones we lost and what we fixed, is in [HISTORY.md](benchmarks/HISTORY.md).**

## Results by task

Time is from the end of the voice to the task being finished (median of the successful runs).

| Task | Baseline | Our agent |
|---|---|---|
| **Static:** "Click the Archive button" | ✅ 3/3, 946 ms | ✅ 3/3, **775 ms** |
| **Form:** "Set the name to Asha, the city to Pune, then click Save" | ✅ 3/3, **869 ms** | ✅ 3/3, 966 ms |
| **Moving:** "Click Start" while the button slides | ✅ 3/3, 1,034 ms | ✅ 3/3, **842 ms** |
| **Popup:** "Click Continue", then a popup covers it | ❌ 0/3 | ✅ 3/3, 1,650 ms * |
| **Changed:** "Click Blue... no wait, click Green" | ❌ 0/3 | ⚠️ 2/3, 796 ms |

\* Plus about 21 s waiting for Groq's free limit, which is not counted. The popup needs 3 model calls and the free plan allows about 2 a minute.

## What this tells us

1. **When things change, our agent usually copes and the baseline never did.** The baseline clicked the wrong place on every popup, and clicked Blue every time.
2. **It is usually under 1 second.** The first correct action came in under a second in 9 of its 14 successful runs. The popup never did.
3. **We cannot say it is faster on simple tasks.** Groq's own delay changed by up to half a second from call to call, which is more than the gap between the two.

**Our one failure:** the speaker paused for about 0.7 s after "Click Blue", and the agent clicked Blue 7 ms before it noticed them speaking again.

## Where the time goes

Our agent, typical run without the popup:

| Step | Time |
|---|---|
| Making sure you have stopped talking, and getting the text | 386 ms |
| Preparing the screenshot | 20 ms |
| **Waiting for Groq's first word** | **332 ms** |
| First word to the action | 50 ms |

Nearly all of it is hearing you and waiting for the model. Our own code takes very little.

## Cost

| | Baseline | Our agent |
|---|---|---|
| Model calls in 15 runs | 18 | 25 |
| Groq's list price per run | $0.0013 | $0.0017 |

We paid nothing, on the free plan. Three of the agent's calls were cancelled partway, so their cost is an estimate.

## How it was tested

- **Baseline:** waits for the full instruction, takes one screenshot, waits for the full answer, then acts.
- **The test page decides** what was clicked and when, not the agent.
- **They took turns** going first, on the same button layouts.
- **The code did not change** during these runs.

**Please keep in mind**

- **It is a small test:** 3 runs per task, one speaker, our own test pages. We planned 5 runs, and stopped at 3 because of Groq's free daily limit and the deadline.
- **The popup is timed on purpose** to appear while the model is thinking. This shows what happens then, not how often it happens in real life.
- **The recordings were trimmed,** and two pauses in the form sentence were shortened.
- **A second baseline** that takes a new screenshot after every action was planned for the form, but not run in this final test.

<details>
<summary><b>All times and ranges</b></summary>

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

"First correct action" also includes runs that failed for another reason: the baseline's 871 ms on Changed is its click on Green, after it had already clicked Blue. The rule to leave out the free-limit waits was set after the first popup run and before all the others.

</details>

**More:** [raw logs](benchmarks/raw/bench-groq-1224-142912) · [earlier test runs, including failures](benchmarks/HISTORY.md) · [how the agent works](ARCHITECTURE.md)
