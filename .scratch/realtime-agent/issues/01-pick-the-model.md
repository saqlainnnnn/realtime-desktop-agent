# 01: Pick the model

**What to build:** Run the 20-call test on local page screenshots and choose the vision model that the baseline, the agent and the demo will all use. Switch from Groq to Gemini if Groq misses more than 1 in 10 clicks or its quota is too small for the benchmark.

**Blocked by:** None (can start immediately). Needs API keys in .env from the user.

**Status:** ready-for-agent

- [ ] Median and range for first token and first complete command, from real calls
- [ ] Click accuracy per page, with every miss listed
- [ ] The choice and the reason recorded for the architecture document
