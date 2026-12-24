# 02: Type an instruction, and it clicks the real screen

**What to build:** The user types an instruction and the agent acts on the live Windows desktop with real capture, mouse and keyboard. Starts on the mock model and switches to the model from ticket 01.

**Blocked by:** None (can start immediately)

**Status:** done, except the real F8 and F9 keys have not been pressed yet

- [x] Dry-run is the default; acting for real needs an explicit flag
- [x] A global hotkey stops the agent, and it refuses to act for real if that hotkey is unavailable
- [ ] Destructive actions wait for F8 (approve) or F9 (reject)
- [x] Caret blinks and clock ticks do not cause a model call
- [x] With the mock model, a real click lands on the right button of the test page, confirmed by the page itself
- [x] With the real model, a typed instruction does the same
