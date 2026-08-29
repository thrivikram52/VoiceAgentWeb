# CURIO — architecture

*Last updated 2026-08-28. Companion to `requirements.md`.*

## Shape

Everything runs on one Mac (M2 Max, 32GB). The phone is a thin client over a
WebSocket. No cloud services, no API keys, no per-token cost.

```mermaid
flowchart LR
    subgraph Phone["iPhone — Safari home-screen app"]
        MIC[mic] --> WS1[WebSocket]
        WS1 --> SPK[speaker]
    end

    subgraph Tunnel["ngrok — fixed domain, HTTPS"]
        NG[overdrawn-province-emu<br/>.ngrok-free.dev]
    end

    subgraph Mac["Mac — one warm process, port 8080"]
        GATE[TokenGate<br/>ASGI middleware] --> SESS[SessionManager]
        SESS --> VAD[Silero VAD]
        VAD --> STT[whisper.cpp<br/>large-v3-turbo]
        STT --> LLM[Ollama<br/>llama3.2:3b]
        LLM --> TTS[Qwen3-TTS 1.7B<br/>MLX · Jugnu voice]
        TTS --> SESS
        SESS --> LOG[(transcripts/*.jsonl)]
        SESS --> MEM[(memory.json)]
    end

    WS1 <--> NG <--> GATE
```

**Why HTTPS is mandatory:** Safari refuses microphone access on a non-localhost
origin without a valid certificate. That single constraint is why the tunnel exists.

## Pipeline, one turn

1. Phone streams Int16 PCM, 16 kHz mono, 512-sample frames (~32ms).
2. Silero VAD segments speech and detects end-of-utterance.
3. whisper.cpp transcribes (~0.4s).
4. Ollama streams a reply **sentence by sentence** (~0.4s to first sentence).
5. Each sentence goes to Qwen3-TTS as it arrives, so audio starts before the reply
   is finished (~1.9s).
6. Audio streams back as Int16 PCM at 24 kHz.

Measured warm: **stt 0.4s · llm 0.4s · tts 1.9s**. TTS dominates. Not optimised
further on purpose — the remaining ~1.4s is better spent on a "thinking" sound than
on engineering.

## Components

| File | Role |
|---|---|
| `server/main.py` | FastAPI app, WebSocket endpoint, `TokenGate`, `/api/reload` |
| `server/session.py` | The pipeline and the state machine. Barge-in lives here. |
| `server/llm.py` | Ollama client, sentence streaming, `speakable()` |
| `server/tts.py` | Piper / XTTS / Qwen3 engines, `_retime()` pacing |
| `server/stt.py`, `server/vad.py` | whisper.cpp and Silero wrappers |
| `server/memory.py` | Transcripts and durable facts |
| `server/topic.py` | The week's topic, its 7-day arc, and the prompt block |
| `server/review.py` | The week read back: counting, then judgement |
| `server/breaks.py` | The play clock, and ChuChu's own goodbye after 10 minutes |
| `server/story.py` | The story machine: written beats, the retell, the moral |
| `server/praise.py` | Noticing a good answer so the screen can celebrate it |
| `server/vision.py` | Looking at what he holds up to the camera |
| `server/config.py` | **Every tunable.** Prompt, voice, model, thresholds. |
| `frontend/` | The PWA: mic capture, playback, barge-in, manifest, icon |
| `start.sh` | Server + tunnel, verified from outside |
| `tools/smoke_talk.py` | End-to-end test against the running server |

Related, in `../VoiceAgentIphone/`: `voicelab/` (voice research, 21 candidates) and
`Jugnu/` (native iOS client — compiles, parked).

## Wire protocol

Implemented twice — `frontend/js/websocket.js` and `Jugnu/Sources/VoiceClient.swift`.
**No shared definition; change one and the other breaks at runtime, not compile time.**

| Direction | Payload |
|---|---|
| → on open | `{"type":"config","sampleRate":16000}` |
| → audio | binary Int16 PCM, 16 kHz mono, 512-sample frames |
| → barge-in | `{"type":"interrupt"}` |
| → picture | `{"type":"image","data":"<base64 jpeg>"}` — shrunk to 768px by the browser |
| ← audio | binary Int16 PCM at `tts_config.sampleRate` (24 kHz) |
| ← control | `state`, `transcript`, `interrupt`, `tts_config`, `error`, `timing`, `praise` |

## Design decisions worth knowing

**Models load once and stay warm.** Reloading between turns would dominate the
latency budget. This is also why `/api/reload` exists: re-reading `config.py`
mutates the existing `Config` object *in place*, so live sessions and the loaded
TTS engines see new values without a model reload.

**Guards live where paths converge, not where the bug appeared.** `speakable()`
strips emoji/markdown/`<think>` in `llm.py` because both the chat path and the
memory-extraction path call the LLM. `_retime()` is applied in both `synthesize()`
and the streaming yield. `_send_audio()` is the single choke point for outgoing
audio. Each was a deliberate choice to fix one place rather than two.

**Small model beats large here.** 30B-A3B OOMed alongside Whisper and TTS. 14B
worked but was slower and followed the format brief *less* faithfully. The job is
style, not reasoning.

**`think: false` on every Ollama request.** Hybrid-thinking models cost ~20× the
latency (6.13s vs 0.31s measured). Harmless on models that do not think, so it is
sent unconditionally rather than behind a per-model branch.

**Auth is one ASGI middleware, not per-route checks.** `@app.middleware("http")`
never sees WebSocket scope — see below.

**Counting and judgement are separated everywhere they meet.** The digest counts
minutes, sittings and questions in plain Python — exact, and a parent can trust
it. Everything else (what he explained, whether he raised the topic himself, is
anything worrying) is a local model reading the week, shown below a line that
says so. The transcript is the record; the model is a hint.

**ChuChu is clever, and that is a reversal.** Until 2026-08-29 he was written to
know LESS than Thrinetra — guess wrong, hand every question back — on the
protégé-effect bet that a child who explains something learns it best. Half of
that bet was right and is kept: he still asks what Thrinetra thinks, and the
story mode is still built around the retelling. But the reason he could not be
trusted with a fact was `llama3.2:3b`, not the design; it called Rama "the king
of India" and hedged "my mom says" through half its answers. On `qwen3:8b` —
same latency warm, measured 0.61s to first sentence — he can be clever and
accurate, so the prompt now says YOU KNOW THINGS, AND YOU ARE ACCURATE, with
"never invent, say you are not sure" as the hard rule.

**The session objective is the parent's, not the app's.** Every session opens on
a question from the topic the parent picked out of the ten. The questions are
written down in `topic.py`, six per topic, and `covered` in `topic.json` tracks
which have been used so a week's sessions land somewhere new each time. Asked to
invent the question instead, qwen3:8b produced "did you know the Ramayana has a
part where a monkey king builds a bridge with stones?" — closed, shaky, and then
repeated four sessions running. The model delivers the question warmly; it is
not the source of it.

**Three models, chosen per job, not one compromise.** `qwen3:8b` for
conversation because it is as fast warm and far more accurate; `qwen3:8b` for the weekly review
because nobody is waiting; `qwen2.5vl:3b` for pictures because it only runs on
the rare turn where there is one. Each is loaded on demand and the vision model
is released after five idle minutes. Total resident when all three are warm is
about 9GB of 32GB.

**A photo never touches the disk.** `vision.py` holds the JPEG for one call and
only its description reaches the transcript, tagged `[showed a picture: …]` so a
parent reading it can never mistake a machine's reading of a photo for something
the child said. A test asserts the module contains no filesystem calls at all —
a camera in a child's app is a different privacy category from a microphone, and
the safest version is the one with nothing to leak.

**The review uses a bigger model than the conversation does.** `review_model`
defaults to `qwen3:8b` while chat stays on `llama3.2:3b`. Latency is what forces
the small model in conversation, and the review runs once a week with nobody
waiting — so the one constraint that shapes every other model choice here simply
does not apply. It matters: `llama3.2:3b` invented safety flags.

**A small model is never trusted with state, a plot, or a verdict.** Three
features hit the same wall and all three were solved by taking the job away from
it. The break nudge as an extra rule on the system prompt was ignored every time
(it became a separate one-shot prompt). Story beats told "in your own words"
produced a pond the crow could drink from, a bamboo stick and a narrator called
Thaddeus (the beats are now spoken verbatim). Asked whether a child's guess was
right, it congratulated a wrong one (nothing judges now — the next beat reveals
the answer a sentence later). The model does what only it can do: react to
whatever the child just said, live. Everything else is data or a counter.

**The review's attribution is enforced in code, not asked for in the prompt.**
`_by_speaker()` drops any "he explained" quote the child did not actually say and
any "mission" that was actually his own line. Attribution across a long
two-speaker transcript is beyond a small model however the prompt is worded, and
a quote on the wrong speaker does not add noise — it inverts the meaning.

## Bugs that cost real time — do not re-discover these

1. **Auth middleware missed the WebSocket.** `@app.middleware("http")` only sees
   `scope["type"] == "http"`. Every HTTP test passed while `/ws` was wide open.
   Fixed with raw ASGI middleware. Locked by `tests/test_auth.py`.

2. **`add_middleware()` after `uvicorn.run()`.** `uvicorn.run()` blocks forever, so
   the real server never registered the gate. **Unit tests could not catch this** —
   importing the module skips `__main__` and reaches the call, so `TestClient` saw
   a gated app while the process was open. Only a request against the running
   server exposed it.

3. **Barge-in cancelled every reply.** `SPEAKING` is set before the LLM runs, but
   the first audio byte leaves 2–3s later. In that gap the client is not playing, so
   it is not muting its mic — it streamed room noise, and the server cancelled the
   reply. Fixed by arming barge-in only after audio has actually been sent.

4. **The TTS dropdown overrode the server config.** `index.html` hardcoded
   `<option value="piper" selected>`; the client POSTs whatever is selected on start.
   Jugnu spoke in the wrong voice regardless of `config.tts_engine`.

5. **ngrok domain / authtoken account mismatch.** A reserved domain belongs to one
   ngrok account; the CLI authtoken must be that same account or the tunnel dies with
   `ERR_NGROK_320`. Currently both are `thrivikram52@gmail.com`.

6. **Restarting too fast makes the tunnel 404.** The old agent holds the reserved
   domain for a few seconds after it is killed, and in that window ngrok answers
   the domain itself with a 404 — so `start.sh`'s outside check failed and took
   the server down with it. `start.sh` now retries three times before giving up.

7. **The review model quoted ChuChu as if it were the child.** Asked what
   Thrinetra explained, `qwen3:8b` returned ChuChu's lines, every run, whatever
   the prompt said. `_by_speaker()` enforces it instead. Locked by
   `tests/test_review.py`.

8. **A prompt's own example came back as the answer.** The safety prompt once
   contained a quotable sentence as an illustration of what counts; the model put
   that exact sentence in its output as if it had found it in the transcript.
   Describe the bar, never give a quotable example.

9. **A UI rewrite dropped two `<script>` tags.** `app.js` uses `AudioManager` and
   `VoiceWebSocket` as globals; without `audio.js` and `websocket.js` it throws on
   its first line, so no listener is ever attached. The page rendered *perfectly*
   and ignored every tap. **A screenshot cannot tell the difference** — that is why
   it survived a review. Locked by `test_page_loads_every_script_it_depends_on`,
   and `app.js` now shows the failure on the squirrel instead of the console.

10. **`<link rel="manifest">` is fetched without credentials.** TokenGate 404'd it
    on every load, so Add to Home Screen silently fell back to guessed metadata.
    Needs `crossorigin="use-credentials"`. Same trap for any sub-resource the
    browser fetches on its own behalf rather than the page's.

11. **Two clients at once killed the whole server.** whisper.cpp is not
    thread-safe and `SpeechToText` is one shared instance called from executor
    threads. A second client connecting mid-turn aborted the process outright —
    `GGML_ASSERT(!sched->is_alloc) failed` — taking every session down, not just
    the two that collided. On a family Mac, two clients is a phone and a laptop.
    Both STT and TTS now hold a lock. Locked by `tests/test_concurrency.py`.

12. **The mic button disabled itself on disconnect.** `micBtn.disabled = !connected`
    meant one tap to stop — or any dropped socket — left a button that could never
    be tapped again without a page reload. The control that *starts* a session must
    never be gated on the session being live.

The common thread: **each component was correct; the seam between components was
not.** Hence `tools/smoke_talk.py`, which pushes real audio at the running server and
asserts a complete, uninterrupted reply. It would have caught 1, 2 and 3. Run it
after any pipeline change.

## Operating it

```sh
./start.sh                                    # server + tunnel, verified
curl -X POST "localhost:8080/api/reload?k=$(cat .jugnu-token)"   # after editing config.py
.venv/bin/python tools/smoke_talk.py /tmp/q.wav                  # prove the pipeline
.venv/bin/python -m pytest -q                                    # 48 tests
.venv/bin/python -m server.review                                # the week, as JSON
```

The parent digest is `/parent?k=…`, same token as everything else. It is one
`GET /api/review` (cached per day; `?refresh=true` rebuilds) plus `GET/POST
/api/topics` for next week's pick. A cold review costs ~15s of local LLM.

**`ACCESS_TOKEN` must be set or the auth gate silently turns off.** `start.sh`
handles it; a manual `python -m server.main` does not.

## Resource budget

| | |
|---|---|
| Qwen3-TTS 1.7B (8-bit) | ~2 GB |
| whisper.cpp large-v3-turbo | ~1.6 GB |
| llama3.2:3b via Ollama | ~2 GB |
| **Total** | **~6 GB of 32 GB** |

Headroom is deliberate. The first attempt (30B-A3B at ~17 GB) died inside `mx.eval`
with 3M pageouts.
