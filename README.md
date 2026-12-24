# realtime-desktop-agent

A voice-controlled computer-use agent for Windows. It watches the screen, listens, and acts, with a target of under one second from the end of speech to the first correct click or keystroke.

Most agents work in sequence: screenshot, wait for the full reply, act, repeat. This one runs four loops at once:

- **observe** keeps only the latest changed frame
- **listen** turns speech into an instruction that can change mid-sentence
- **infer** streams commands from the model, and cancels when the instruction changes
- **execute** checks that each target is still where the model saw it, then acts

## Status

Work in progress. The loops, safety checks and live screen capture work with a mock model. There are no real-model or voice results yet, so there are no latency numbers here yet.

## Run the tests

```
uv sync
uv run pytest
```

Tickets are in [.scratch/realtime-agent/issues](.scratch/realtime-agent/issues).
