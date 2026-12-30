# Architecture

**Real-time concurrent computer-use agent for Windows.** Continuously observes the screen at 30 FPS, streams microphone audio to STT, runs streaming vision-language inference over a warm HTTP/2 connection, and validates target pixels immediately before every Win32 input event.

## End-to-End Latency Profile

Example trace for *"Click the Archive button"* (`qwen/qwen3.8-27b` on Groq, [static-1-agent-try1.jsonl](benchmarks/raw/bench-groq-1224-142912/static-1-agent-try1.jsonl)):

| Elapsed after end of speech | Stage | Notes |
|---:|---|---|
| 0 ms | Speech stops | Latest frame is already captured in `AgentState.frame` |
| 355 ms | STT finalization | 300 ms RMS silence detection + 300 ms zero-pad burst + WebSocket `finalize` |
| 355–385 ms | Frame prep | **0 ms** on pre-prepared static/form frames (`_prepare_frames` background worker); ~20–30 ms on 30 FPS moving scenes |
| 719 ms | First token | Persistent HTTP/2 connection warmed via `GET models` at startup |
| 768 ms | First JSONL command | Incremental `JsonlBuffer` emits the first command before stream completion; `check_target()` passes |
| **775 ms** | **Page receives click** | Atomic `SendInput` (move + down + up in one syscall) |

## Concurrency & Loop Topology

Instead of a sequential `capture → infer → execute → repeat` loop, four `asyncio` tasks share a single-threaded `AgentState` coordinated by a broadcast `Signal` (`asyncio.Event` swap-and-set so `wait_for(predicate)` wakes all waiters without missed notifications). Blocking C/COM work is isolated onto dedicated worker threads.

```mermaid
flowchart TB
    Mic([Microphone 16 kHz PCM]) --> Listen
    Screen([DXGI Desktop Duplication]) --> Observe

    subgraph Process["Single Python Process (asyncio event loop + dedicated COM/CPU threads)"]
        Listen["<b>LISTEN</b><br/>RMS Endpointer + WebSocket STT<br/>versioned transcripts + barge-in"]
        Observe["<b>OBSERVE (30 FPS)</b><br/>dxcam thread + 480 px grayscale diff<br/>single-slot frame overwrite"]
        State[("<b>AGENT STATE</b><br/>frame slot + frame_seq<br/>instruction + intent_version<br/>speaking + dead_calls + queue")]
        Prep["<b>FRAME PREP (bg thread)</b><br/>UIA MTA thread + OpenCV marks<br/>+ JPEG/base64 pre-encoding"]
        Infer["<b>INFER</b><br/>HTTP/2 SSE JSONL stream<br/>barge-in & version cancellation"]
        Execute["<b>EXECUTE</b><br/>speaking gate + check_target()<br/>destructive confirm + SendInput"]

        Listen -->|"intent_version / speaking"| State
        Observe -->|"put_frame() overwrite"| State
        State --> Prep
        Prep -.->|"cached view + marks + jpeg_b64"| Infer
        State --> Infer
        Infer -->|"incremental JSONL commands"| Execute
        Execute -.->|"target_lost -> invalidate_call()"| State
    end

    Listen <-->|"WSS linear16"| STT(["Smallest AI Pulse"])
    Infer <-->|"HTTP/2 SSE"| LLM(["Qwen 3.8 27B (Groq)<br/>or Gemini 3.1 Flash-Lite"])
    Execute -->|"Win32 SendInput"| Input([Mouse & Keyboard])
```

### Shared-State Invariants

Every `Command` is tagged with `(frame, intent_version, call_id)` at parse time. Before any side effect, `Executor._obsolete()` enforces three monotonic guards:
1. `state.killed` — global `Ctrl+Alt+Q` kill latch immediately halts all loops and flushes the queue.
2. `command.intent_version != state.intent_version` — any change in normalized instruction words bumps `intent_version`, flushes queued commands, and aborts the active HTTP/2 stream.
3. `command.call_id in state.dead_calls` — a `target_lost` check invalidates the remainder of that model call's plan (preventing downstream actions like `type` from landing on a popup) and triggers re-inference on the fresh frame.

## Solving the Four Core Problems

### 1. Backpressure: 30 FPS Capture vs ~2 FPS Inference
- **Single-slot overwrite (`AgentState.put_frame`):** Frames are never queued. A newer changed frame atomically replaces `state.frame` and increments `frames_replaced`.
- **Change gating (`ObserveConfig`):** Each grab is downsampled to `480 px` grayscale and diffed (`pixel_delta=20`) against the last *published* frame (so slow drifts accumulate). `min_pixels=40` ignores blinking carets and taskbar clocks; after an agent action, the threshold tightens to `min_pixels_after_action=8` so subtle UI feedback still publishes.
- **Off-critical-path preparation (`InferLoop._prepare_frames`):** A single-slot background task pre-computes UIA boxes, Set-of-Mark overlays, and base64 JPEG encoding while the user is speaking (staying idle on continuous background animations when no speech/instruction is active). On cache hit, `marks` and `encode` drop to **0 ms** on the critical path.

### 2. UI Mutation During Inference (`staleness.py`)
Just before clicking or typing, `Executor` grabs a fresh frame and runs `check_target(source, current, x, y)` in a worker thread:
1. **In-place check:** compares a `48x48` (`half=24`) RGB patch around `(x, y)`. If `<= 2%` of pixels changed by `> 25` per channel, click immediately (`status="ok"`).
2. **Flat-patch rejection:** if `patch.std() < 4.0`, never relocate (a solid-color patch matches everywhere) → `status="lost"`.
3. **Relocation search:** runs grayscale `cv2.matchTemplate(TM_CCOEFF_NORMED)` within a `320 px` radius (requiring `score >= 0.90`).
4. **Subpixel-tolerant pixel verification (`differs`):** correlation ignores brightness/color shifts and Windows ClearType/DPI scaling redraws text slightly differently at every coordinate. A `3x3` morphological `dilate`/`erode` envelope forgives 1-pixel subpixel shifts while strictly requiring `<= 0.5%` (`max_changed_moved=0.005`) pixels outside the envelope—catching relabelled buttons (`"Save"` vs `"Close"`) and greyed-out controls.
5. **Ambiguity guard:** masks the peak and checks the runner-up; if another match sits within `0.03` of the best score (duplicate icons/buttons), refuses to guess → `status="lost"`.
6. **Recovery:** `"moved"` clicks the relocated coordinates; `"lost"` pushes the fresh frame, records `lost_label`, invalidates the rest of the call, and re-infers (up to `MAX_LOST_TARGETS = 3`).

### 3. Mid-Sentence Intent Changes & Barge-In (`listen.py`, `infer.py`)
- **Holding non-reversible actions:** `Executor` blocks clicks/typing while `state.speaking or not state.intent_final`; only reversible actions (`move`, `scroll`) may run early.
- **Sustained barge-in stream abort:** when a call is in flight for a final instruction and the user starts speaking again (`speech_start` notifies `state.signal`), `_wait_obsolete()` waits `barge_in_cancel_s = 0.25 s`. Brief coughs or `"um"`s finish inside 250 ms without wasting the call; sustained speech aborts the HTTP/2 stream immediately (`reason="barge_in"`) well before STT emits the first partial, and recovers automatically if the sustained audio turns out to be filler only.
- **Transcript joining & deduplication:** `Listener` joins follow-ups/corrections (`"no wait..."`, `"scroll more"`) while keeping fresh back-to-back commands after completion separate (`continues=False`), and `join_segments()` strips duplicated boundary words and STT glued suffixes (`"ClickBlue"` + `"blue"` → `"Click blue"`).

### 4. Continuous Awareness Without Burning Credits
- **Zero idle inference:** `InferLoop._should_infer()` never calls the model without a non-empty instruction, and `Observer` suppresses clock/caret noise.
- **Low-latency local endpointing (`Endpointer`):** tracks the `10th` percentile RMS energy over a sliding `2 s` window as the room's noise floor. After `300 ms` of silence (`silence_ms=300`), `SmallestSpeech.finalize()` bursts `300 ms` of zero-padded PCM ahead of `{"type":"finalize"}` so the STT server commits the final word immediately (~355–405 ms total instead of waiting 600+ ms).
- **Incomplete-utterance gating:** single-word fragments and trailing prepositions/verbs (`"click"`, `"the"`, `"no"`, `"wait"`) never trigger execution.
- **Quota-aware rate limiting:** token-bucket `RateLimiter` respects server `Retry-After` headers and exposes `--early-calls` (auto-enabled when `calls_per_min >= 10`, disabled on Groq's `2.2 calls/min` free tier to avoid burning quota on partials).

## Hybrid UI Targeting: Windows UI Automation + Pixel Fallback

Fast VLMs read labels well but predict pixel coordinates poorly: in our model probe, `qwen/qwen3.8-27b` hit **1/20** raw coordinate targets vs **4/5** with Set-of-Mark numbered boxes at similar speed.

- **Windows UI Automation (`uia.py`):** on live Windows desktops, `UiaFinder` runs on a dedicated MTA thread (`CoInitializeEx(COINIT_MULTITHREADED)`) and queries the foreground window via `UIAutomationCore.dll` `FindAllBuildCache` (single cross-process COM round-trip with an `80 ms` timeout) for enabled, on-screen interactive `ControlType`s (`Button`, `Edit`, `Hyperlink`, `MenuItem`, `TabItem`, `ListItem`, `CheckBox`, `ComboBox`, etc.).
- **Hybrid merge & non-overlapping tags (`marks.py`):** UIA boxes are sorted **smallest-first** (so leaf buttons are not swallowed by enclosing rows), supplemented with high-confidence OpenCV closed-contour outlines (`_boxes`) for custom-drawn controls, and fall back to morphological text blobs (`_text`) only when UIA returns `< 4` controls (non-accessible apps, canvas, or headless images). `place_tag()` selects from 4 positions (`left`, `top-left`, `top-right`, `inside`) to avoid overlapping tags on dense toolbars.

## Win32 Systems Boundaries & Safety

| Mechanism | Implementation | Why |
|---|---|---|
| **DPI alignment** | `SetProcessDpiAwareness(2)` (`win.py`) | Prevents capture/click coordinate mismatch under Windows display scaling |
| **COM thread affinity** | Dedicated single-thread executor for `dxcam`, separate MTA thread for UIA | `dxcam` is not thread-safe; also works around `dxcam 0.3`'s double-free bug in `release()` |
| **Atomic input** | Single Win32 `SendInput` batch for `move + down + up` (`WindowsInput.click`) | Prevents real user mouse movement from landing between move and click |
| **Focus settle & interruptible typing** | `25 ms` `focus_settle_s` after clicking an input, then `KEYEVENTF_UNICODE` in 8-char chunks | Prevents dropped leading chars on Electron/web apps while checking kill/intent between chunks |
| **Safety controls** | Dry-run default (`--live` required); global `Ctrl+Alt+Q` via `RegisterHotKey`; destructive regex + model flag gated on `F8`/`F9`; voice stop words (`"stop"`, `"never mind"`) | Never acts without a registered kill hotkey; blocks accidental send/delete/pay |
| **Screen-recorder-safe overlays** | `Captions` (blanked in screenshots via `hide`), `TargetFlash` (click/relocation ring auto-hidden on `call_start`), `WaitTimer` (`WDA_EXCLUDEFROMCAPTURE`) | Viewers see live status and relocated clicks without polluting model inputs |
| **Clean browser teardown** | `taskkill /F /T /PID` in `testpage.py` | Kills Chrome's GPU/renderer child processes on Windows to prevent RAM leaks across benchmark runs |

## Design Choices, Prompt Caching & Known Limits

- **Local process vs WebRTC:** screen capture, STT client, and `SendInput` all run on the same Windows host; adding WebRTC encode/decode would add latency for zero architectural benefit in a single-machine desktop agent.
- **Prompt caching observation:** `SYSTEM_PROMPT` is kept constant and placed first for prefix caching, and `cloud.py` parses `cached_tokens` / `cachedContentTokenCount`. Across all Groq benchmark calls, **`cached_tokens` was `0`**—our ~350-token system prompt sits below typical 1,024-token automatic prefix-caching thresholds, and each user turn carries a fresh screenshot. Moving to a multi-turn cached prefix or >1,024-token static tool/system block would unlock cache hits on providers that support vision prefix caching.
- **Model choice:** `qwen/qwen3.8-27b` on Groq gives ~170–330 ms TTFT (vs ~600–940 ms on tuned `gemini-3.1-flash-lite` at `MEDIA_RESOLUTION_MEDIUM`), enabling <1 s end-to-end voice actions on static, moving, and changed-instruction tasks.
- **Known limits:**
  - A ~0.7 s pause mid-sentence can trigger execution before `"no wait"` begins (latency vs impatience tradeoff; semantic end-of-turn detection is the clean next step).
  - Pure RMS energy VAD can false-trigger in noisy rooms (Silero VAD would replace energy thresholding cleanly).
  - No post-action visual verification loop yet.
  - Primary monitor only, Windows 10/11 only.

Benchmarks and raw logs: [BENCHMARKS.md](BENCHMARKS.md)
