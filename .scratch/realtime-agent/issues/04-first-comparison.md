# 04: First baseline vs agent number

**What to build:** One command runs the baseline and the agent on the static click page and prints the comparison. Baseline: final transcript, screenshot, full response, then run every command.

**Blocked by:** 01, 02

**Status:** done

- [x] Same model, prompt, image size and page layouts for both
- [x] Baseline and agent runs alternate
- [x] Latency runs from the end of the instruction to the first correct click or keystroke
- [x] Success and wrong clicks come from the page's own events
- [x] Failed runs are kept in the raw log
- [x] Quota waits are reported separately from latency
