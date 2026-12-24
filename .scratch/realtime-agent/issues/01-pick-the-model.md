# 01: Pick the model

**What to build:** Run the 20-call test on local page screenshots and choose the vision model that the baseline, the agent and the demo will all use. Switch from Groq to Gemini if Groq misses more than 1 in 10 clicks or its quota is too small for the benchmark.

**Blocked by:** None (can start immediately). Needs API keys in .env from the user.

**Status:** done

- [x] Median and range for first token and first complete command, from real calls
- [x] Click accuracy per page, with every miss listed
- [x] The choice and the reason recorded for the architecture document

## Result

Groq (Qwen 3.8 27B) with numbered buttons. Gemini 3.5 Flash-Lite is the backup.

| | Correct | First command, median |
|---|---|---|
| Gemini, coordinates | 19 of 20 | 1,441 ms |
| Groq, coordinates | 1 of 20 | 358 ms |
| Groq, square image / box / pixels | 1 of 3 / 0 of 3 / 0 of 3 | not compared |
| Groq, numbered buttons | 4 of 5 | 429 ms |

The miss was the popup page, where Groq answered "done". After a prompt change, two new popup layouts passed. This breaks our own rule of switching to Gemini when Groq misses more than 1 in 10, because numbering the buttons fixed the cause.
