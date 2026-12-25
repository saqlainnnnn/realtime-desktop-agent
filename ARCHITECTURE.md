# Architecture

**You speak. It looks at your screen, clicks and types.** The target is under 1 second from the end of your voice to the first correct action.

## How it runs

It is one Python program on your Windows PC, with two cloud services: one turns speech into text, the other is the AI model that reads the screen.

This is one real command, *"Click the Archive button"*, from the benchmark:

| Time after you stop talking | What happens |
|---|---|
| 0 ms | You stop talking. The latest screenshot is already waiting. |
| 362 ms | It is sure you have finished, and has your words as text. |
| 389 ms | It has numbered every button on the screenshot and sent it to the model. |
| 719 ms | The model starts to answer. |
| 768 ms | The first command is in: *click Archive*. The target has not changed, so it clicks. |
| **775 ms** | **The page receives the click.** |

## High-level design

A normal agent works in a line: listen, screenshot, wait for the whole answer, act. Ours runs **four loops at the same time**, all sharing one small piece of memory.

```mermaid
flowchart TB
    Mic([Microphone]) --> Listen
    Screen([Screen]) --> Observe

    subgraph PC["One Python program on your PC"]
        Listen["<b>LISTEN</b><br/>speech to instruction"]
        Observe["<b>OBSERVE</b><br/>watch the screen, 30 times a second"]
        State[("<b>SHARED STATE</b><br/>newest screenshot<br/>current instruction + version")]
        Infer["<b>INFER</b><br/>ask the model, stream the answer"]
        Execute["<b>EXECUTE</b><br/>check, then act"]
        Listen --> State
        Observe --> State
        State --> Infer
        Infer -->|"one command at a time"| Execute
        Execute -.->|"target gone: look again"| State
    end

    Listen <--> STT(["Speech service<br/>Smallest AI"])
    Infer <--> LLM(["Vision model<br/>Qwen 3.8 27B on Groq"])
    Execute --> Input([Mouse and keyboard])
```

| Loop | What it does | The trick |
|---|---|---|
| **Observe** | Watches the screen | Keeps only the **newest** screenshot. Old ones are thrown away, never queued. |
| **Listen** | Turns your voice into an instruction | Every change of words gets a new **version number**. |
| **Infer** | Asks the model what to do | Reads the answer **as it arrives**, so the first command runs before the rest is written. |
| **Execute** | Clicks and types | Checks **"is this still right?"** just before every action. |

**The key idea:** every command remembers which screenshot and which instruction version it came from. If either is out of date, the command is not used.

## The four hard problems

**1. The screen changes 30 times a second, the model answers about twice.**
There is room for one screenshot only. The model always gets the newest one and never falls behind.

**2. The button moves while the model is thinking.**
Just before clicking, it compares the target with what the model saw.

| The target is... | It will... |
|---|---|
| the same | click |
| moved nearby | click the new place |
| gone or covered | not click, and ask the model again |

**3. You change your mind mid-sentence.**
*"Click Blue... no wait, click Green."* New words mean a new version. The answer for the old version is cancelled, and clicks are held while you are talking.

**4. Staying alert without wasting money.**
No instruction means no model calls. Neither does a blinking cursor or a ticking clock. The model is only asked when you pause.

## Why numbered buttons

The fast model reads well but aims badly: asked for screen coordinates, it hit **1 of 20** targets. So our code finds the buttons and draws a number on each, and the model just says *"number 5"*. In a first small test that got **4 of 5** right, at nearly the same speed.

## Safety

- **Practice mode by default.** It only touches the mouse if you add `--live`.
- **Ctrl+Alt+Q** stops everything at once.
- **Send, delete and pay** wait for you: F8 for yes, F9 for no.
- **Saying "stop" or "never mind"** cancels the current instruction.
- **Bad answers from the model** are ignored, such as a button number that does not exist.

## Main choices

| We chose | Over | Because |
|---|---|---|
| Qwen 3.8 27B on Groq | Gemini 3.5 Flash-Lite | About 3 to 4 times faster to its first command |
| Looking at pixels | Reading the app's internals | Works in any app |
| Comparing pixels before a click | Asking the model again | Takes milliseconds, costs nothing |
| Everything on one PC | WebRTC streaming | The screen and the mouse are on the same machine |

## Known limits

- **A pause of about 0.7 s counts as "finished".** It may act before you add "no wait".
- **Badly misheard words** can still lead to a wrong click.
- **It does not check its own work** after acting.
- **Busy web pages:** it misses some links and menus when numbering.
- **One monitor, Windows only.** Screenshots go to Groq and audio to Smallest AI.

Results: [BENCHMARKS.md](BENCHMARKS.md)
