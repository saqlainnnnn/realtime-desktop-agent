# 03: Speak instead of typing

**What to build:** The user speaks and the agent acts, using Smallest Pulse streaming speech. This is the first full demo.

**Blocked by:** 02

**Status:** ready-for-agent

- [ ] Partial transcripts start inference early, but clicks and typing wait for the end of speech
- [ ] The agent detects the end of speech itself and asks for the final transcript at once, instead of waiting for the delayed one
- [ ] Changing the instruction mid-sentence cancels the old work
- [ ] The user can record a voice clip and the agent can replay it
