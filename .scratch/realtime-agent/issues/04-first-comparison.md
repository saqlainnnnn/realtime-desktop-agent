# 04: First baseline vs agent number

**What to build:** One command runs the baseline and the agent on the static click page and prints the comparison. Baseline: final transcript, screenshot, full response, then run every command.

**Blocked by:** 01, 02

**Status:** ready-for-agent

- [ ] Same model, prompt, image size and page layouts for both
- [ ] Baseline and agent runs alternate
- [ ] Latency runs from the end of the instruction to the first correct click or keystroke
- [ ] Success and wrong clicks come from the page's own events
- [ ] Failed runs are kept in the raw log
- [ ] Quota waits are reported separately from latency
