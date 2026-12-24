# Architecture

You speak, and the agent clicks and types on your real Windows screen. The goal is under one second from the end of speech to the first correct click or keystroke.

> **Status:** draft. The loops, safety checks, live screen capture and model connection are built. Voice is designed but not built yet.

## Overview

A traditional agent does one thing at a time: take a screenshot, wait for the full reply, act, repeat. Every wait adds up. This agent runs four loops at once, so it can prepare an answer while you are still talking and act on the first command while the rest is still arriving.

```mermaid
flowchart LR
    Screen([Screen]) --> Observe
    Mic([Microphone]) --> Listen
    Observe -->|"latest changed frame"| State[("Shared state<br/>1 frame, 1 instruction + version")]
    Listen -->|"new words, version + 1"| State
    State -->|"wakes on change"| Infer
    Infer <-->|"numbered screenshot out, commands in"| Model([Vision model])
    Infer -->|"one command at a time"| Queue[["Action queue"]]
    Queue --> Execute
    Execute -->|"still valid?"| Input([Mouse and keyboard])
    Execute -.->|"target gone: look again"| State
```

| Loop | Job |
|---|---|
| **Observe** | Captures the screen at up to 30 FPS and publishes a frame only if something meaningful changed. |
| **Listen** | Turns speech into an instruction. Every change to the words raises its version number. |
| **Infer** | Numbers the buttons on the latest frame, sends it with the instruction to the model, and queues each command as soon as its line is complete. |
| **Execute** | Checks that each command is still right, then runs it. |

Every command carries two things: the **frame** the model was looking at, and the **instruction version** it was answering. Almost all the safety below comes from checking those two just before acting.

## Numbered buttons

The model never gives coordinates. Our code finds things that look clickable, draws a number on each, and the model answers with a number: `{"action":"click","mark":4,"label":"Save"}`. We already know where number 4 is.

This came from testing. With plain coordinates, the fast model (Qwen 3.8 27B on Groq) named the right button but put it in the wrong place, hitting 1 of 20. A slower model (Gemini 3.5 Flash-Lite) hit 19 of 20, but took a median of 1,441 ms to produce its first command. Numbering the buttons let us keep the fast one: 4 of 5 pages in a first small test, at a median of 429 ms. The one miss, a popup, was then fixed in the prompt.

## The problem

Models take far longer to answer than screens and people take to change. By the time a click arrives, the button may have moved or the user may want something else, so speed is only useful if stale answers are caught.

## The four hard problems

### 1. The screen runs at 30 FPS and the model at about 2

There is one frame slot, not a queue. A new frame replaces the old one, so the model always sees the latest screen and never works through a backlog. The frame is picked at the last moment before a call, after any waiting.

### 2. The UI changes while the model is working out a click

Just before a click, the agent captures the screen again and compares a 48-pixel square around the target with what the model saw.

- **Same:** click.
- **Moved:** search up to 200 pixels around it, and click the new position.
- **Gone, covered, relabelled, or two identical matches:** do not click. Drop the rest of that plan and ask the model again.

If the target is lost three times in a row, for example inside a playing video, the agent gives up instead of using up quota.

### 3. The user changes their mind mid-sentence

New words raise the instruction version. That cancels the model call in progress and empties the queue. Commands that slip through are rejected because their version is old.

Work starts early, but only safe actions run early. While you are still speaking, the agent may move the pointer or scroll. Clicks and typing wait until you finish. If the final words match the early ones, the call already in progress is kept.

```mermaid
sequenceDiagram
    actor User
    participant Listen
    participant Infer
    participant Execute
    User->>Listen: "Click Blue"
    Listen->>Infer: version 1 (still speaking)
    Infer->>Execute: click Blue (version 1)
    Note over Execute: Held until speech ends
    User->>Listen: "no wait, click Green"
    Listen->>Infer: version 2
    Note over Infer: Cancel version 1
    Note over Execute: Throw away click Blue
    Infer->>Execute: click Green (version 2)
    User-->>Listen: stops speaking
    Listen->>Execute: instruction is final
    Note over Execute: Target unchanged, so click Green
```

### 4. Staying aware without burning credits

- No instruction, no calls. An unchanged screen makes no calls either.
- Small changes such as a blinking caret or a ticking clock are ignored.
- Partial speech must be stable for 150 ms before it triggers a call.
- If the model says "done" before anything has been done, it is asked once more, and then believed.
- A calls-per-minute cap limits the worst case. Cancelled calls count towards it.
- Screenshots are shrunk to 1280 pixels wide, and the fixed part of the prompt comes first so providers that cache prompts can reuse it.

## Safety

- **Dry run is the default.** Acting for real needs `--live`.
- **Kill hotkey:** `Ctrl+Alt+Q` stops everything, even halfway through typing. The agent refuses to start if another program already uses that hotkey.
- **Risky actions ask first:** anything that looks like send, delete or pay waits for `F8` (yes) or `F9` (no). No answer means no action. The target is checked again after you approve.
- **Model output is not trusted.** Unknown actions, numbers that are not on the screen, unlabelled clicks and hidden Enter presses inside typed text are rejected.
- **If any loop crashes, the agent stops.**

## Decisions and trade-offs

| Chose | Instead of | Why | What it costs us |
|---|---|---|---|
| Everything on one machine | WebRTC | Capture and control run on the same PC, so there is nothing to stream between machines | Remote control would need a transport added |
| Qwen 3.8 27B on Groq | Gemini 3.5 Flash-Lite | About a third of the delay to the first command | Needs numbered buttons, and the free tier allows only 100 calls a day |
| Numbered buttons | Asking the model for coordinates | Turns pointing, which the fast model is bad at, into reading, which it is good at | It can only click what our button finder spots |
| Pixels only | Windows accessibility tree | Works in any app, and matches "sees your screen" | We have to find the buttons ourselves |
| Comparing pixels before a click | Asking the model again | Takes milliseconds instead of another call | Cannot understand meaning, only appearance |
| One JSON command per line | One JSON reply | The first action can run before the reply ends | A broken line is skipped, not repaired |
| Hold clicks until speech ends | Click on partial speech | A wrong click cannot be taken back | Clicks can never beat the end of speech |
| Hotkey to confirm | Voice to confirm | Misheard speech could approve something harmful | You need a hand free |
| Cloud speech (Smallest) | Local Whisper | Built for streaming, with no GPU setup | Needs a network, and audio leaves the machine |
| dxcam capture | mss | About 4 ms per grab against 23 ms on the test laptop | Windows only |
| Python on Windows | Python in WSL | WSL cannot directly capture or control the Windows desktop | Not portable |

## Known limits

- **It does not check its own work.** The model may say "done" before seeing the result. A second look would cost another call per task. The benchmark is not fooled, because the test page decides success.
- **A small gap remains** between the last check and the click. A button that moves in those few milliseconds can still be missed.
- **The button finder misses things on busy pages.** It found all 80 buttons and fields on our test pages. On Wikipedia it missed most links inside paragraphs, and on Hacker News the whole menu bar.
- **Risky actions are found by their label** or by the model flagging them. An unusual label could slip through.
- **A look-alike can pass.** If one button is replaced by another that looks the same, pixels cannot tell them apart.
- **Primary monitor only.** Apps running as administrator can block the input.
- **Screenshots go to the model provider,** so private windows should be closed.

Results are in the [README](README.md).
