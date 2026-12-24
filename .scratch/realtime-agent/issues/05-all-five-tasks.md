# 05: All five tasks, small run

**What to build:** The comparison covers static click, form fill, moving button, popup mid-inference, and instruction changed mid-task, using the user's recorded voice. 2 runs per task, to find what is slow.

**Blocked by:** 03, 04

**Status:** done

- [x] Time split by stage: capture, encode, network, first token, first complete command, execute
- [x] The one-action-per-screenshot baseline runs on form fill
- [x] The popup appears at the same moment after speech for baseline and agent
- [x] Tokens reported at list price, with cancelled calls estimated and labelled
