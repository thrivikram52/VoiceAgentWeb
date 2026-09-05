# CURIO — architecture

*Updated 2026-08-29. Companion to `requirements.md` (what and why) and
`feedback.md` (what Thrinetra said). Pictures: `architecture.svg`, `brain.svg`.*

The app is **CURIO**. The character is **ChuChu**.

---

## 1. Shape

Everything runs on one Mac (M2 Max, 32GB). The phone is a thin client over a
WebSocket. No cloud AI, no API keys, no per-token cost, and nothing a child says
leaves the house.

```mermaid
flowchart LR
    subgraph Phone["iPhone — home-screen app"]
        MIC[mic] --> WS1[WebSocket]
        CAM[camera] --> WS1
        WS1 --> SPK[speaker]
    end
    subgraph Tunnel["ngrok — fixed domain, HTTPS"]
        NG[overdrawn-province-emu<br/>.ngrok-free.dev]
    end
    subgraph Mac["Mac — one warm process, port 8080"]
        GATE[TokenGate<br/>ASGI middleware] --> SESS[SessionManager]
        SESS --> DIM{{"which of the three C's?"}}
        DIM --> VAD[Silero VAD]
        VAD --> STT[whisper.cpp<br/>large-v3-turbo]
        STT --> LLM[Ollama<br/>qwen3:8b]
        SESS --> VIS[Ollama<br/>qwen2.5vl:3b]
        LLM --> TTS[Qwen3-TTS 1.7B<br/>MLX · ChuChu's voice]
        TTS --> SESS
        SESS --> LOG[(transcripts/*.jsonl)]
        SESS --> STATE[(six small JSON files)]
    end
    WS1 <--> NG <--> GATE
```

**Why HTTPS is mandatory:** Safari refuses microphone access on a non-localhost
origin without a valid certificate. That single constraint is the only reason
there is an outside service in this diagram at all.

---

## 2. One turn, end to end

1. Phone streams Int16 PCM, 16 kHz mono, 512-sample frames (~32ms).
2. Silero VAD segments speech. **1400ms of silence** ends his turn — *his*
   pauses set that number, not our latency budget.
3. whisper.cpp transcribes (~0.6s).
4. The turn branches: story running? picture? owed an answer? or free talk.
5. The reply is produced — streamed sentence by sentence for free talk, spoken
   verbatim for written content.
6. Each sentence goes to TTS as it arrives, so audio starts before the reply is
   finished. First sentence ~0.61s.
7. Audio streams back as Int16 PCM at 24 kHz.

**He can interrupt at any point and ChuChu stops in 3–7ms.** Everything that
speaks goes through `_spawn()`, which runs it as the cancellable pipeline task.
Awaited inline instead, it blocks the WebSocket receive loop and the server
cannot even hear the interrupt — that was a real bug, on two paths, for a day.

---

## 3. Components

| File | Role |
|---|---|
| `server/main.py` | FastAPI, WebSocket, `TokenGate`, `NoCache`, asset versioning, `/api/*` |
| `server/session.py` | The pipeline, the state machine, barge-in, the dimension branch |
| `server/dimensions.py` | **The spine.** Which C a session opens on; Communication's content |
| `server/curiosity.py` | 100 questions, each with its true answer. Ask → guess → tell |
| `server/story.py` | 18 written stories, invention as backstop; beats, retell, moral |
| `server/topic.py` | The parent's weekly topic and its seven-day arc |
| `server/memory.py` | Transcripts, durable facts, and the parent's edits |
| `server/breaks.py` | The play clock and ChuChu's own goodbye |
| `server/praise.py` | Noticing a good answer so the screen can celebrate it |
| `server/vision.py` | Looking at what he holds up. Writes no files, ever |
| `server/review.py` | The week read back: counting, then judgement |
| `server/prompts.py` | Loader for `prompts/` — 14 prompts as plain text |
| `server/llm.py` | Ollama client, sentence streaming, `speakable()` |
| `server/tts.py` | Piper / XTTS / Qwen3 engines, `_retime()` pacing |
| `server/stt.py`, `server/vad.py` | whisper.cpp and Silero wrappers, both lock-guarded |
| `server/config.py` | **Every tunable.** Models, voice, thresholds |
| `prompts/` | Everything ChuChu is told to say. Content, not code |
| `frontend/` | The PWA: mic, playback, barge-in, camera, and the parent digest |
| `start.sh` | Server + tunnel, verified from outside |
| `tools/smoke_talk.py` | End-to-end test against the running server |

---

## 4. State on disk — six small files

| File | Holds | In git |
|---|---|---|
| `transcripts/*.jsonl` | Every line, both sides, timestamped. **The record.** | yes |
| `memory.json` | Up to 12 durable facts. Parent-editable from `/parent` | yes |
| `topic.json` | The week's topic, day of arc, questions already used | yes |
| `dimensions.json` | Which C was last, and the running split | no |
| `curiosity.json` | Which of the 100 wonders he has been asked | no |
| `stories.json` | Which stories he has heard, and when | no |
| `playtime.json` | The play clock | no |

**No database and no server.** Every one is readable, deletable and diffable —
which is the safety story for a child's data, and the reason the parent can edit
memory in a text box. That property outranks retrieval cleverness; see §10.

---

## 5. The models — chosen per job, not one compromise

| Model | Job | Why this one |
|---|---|---|
| `qwen3:8b` | conversation | 0.61s to first sentence warm — as fast as a 3B and far more accurate. `llama3.2:3b` called Rama "the king of India" |
| `qwen3:8b` | the weekly review | Nobody is waiting; ~15s is fine. `llama3.2:3b` invented safety flags |
| `qwen2.5vl:3b` | looking at pictures | 0.8s warm, runs only on the rare turn with a photo, released after 5 idle minutes |
| Qwen3-TTS 1.7B (MLX) | ChuChu's voice | Voice designed from a plain-English description; no cloning needed |
| whisper.cpp large-v3-turbo | speech in | 0.6s |
| Silero VAD | endpointing | Cheap; a fresh instance per session because it is stateful |

About 12GB resident with everything warm, of 32GB.

`think: false` on every Ollama request — hybrid thinking costs ~20× the latency
and leaks reasoning into speech.

**Challenged and defended (2026-08-30):** `gemma4:26b-a4b-it-qat` ran the same
battery via `tools/eval_models.py`. Better prose, but 1.0–1.2s to first sentence
against qwen3's 0.30s, 15GB against 5.6GB, and it confidently invented a wrong
name twice ("Hanuman's son is Angada") — the one failure this project treats as
worst-case. qwen3:8b's own vice (echoing a prompt's example verbatim) fails
safe and is fenced by the facts bank. Re-run the bake-off, don't re-argue it.

---

## 6. The brain

**Eight places a model is asked anything. Seven are one-shot with no history.**
Only free talk is a stateful conversation. Full map in `brain.svg`.

| | When | Call |
|---|---|---|
| 1 | he connects (Communication) | one-shot |
| 2 | free talk | `chat()` — the **only** call with history, last 10 turns |
| 3 | he interrupts a story | one-shot |
| 4 | he shows a picture | two one-shots, two models |
| 5 | ten minutes are up | one-shot |
| 6 | he closes the app | one-shot, off the critical path |
| 7 | once a week | two one-shot JSON calls |
| 8 | he guessed a wonder | one-shot, with the true answer handed over |

### The rule the whole brain is built on

> **The model delivers. It is never the source of anything that has to be right.**

Learned five times, each time expensively:

| Attempt | What happened | Fix |
|---|---|---|
| "Also end the conversation", appended to the system prompt | ignored every run | its own one-shot prompt |
| Story beats told "in your own words" | gave the crow a pond he could drink from | beats spoken verbatim |
| "Say whether his guess was right" | congratulated a wrong guess | nothing judges; the next beat reveals it |
| "Invent the topic question" | a closed quiz question, then the same one four days running | 60 written questions |
| "Explain why the sky is blue" | confident, wrong, forgettable physics | 100 answers written down |

Corollary: **anything that must be varied is picked in code.** A prompt's own
examples come back as its answer — measured four separate times, most recently
when "a mango, a dry patch of shade" produced *The Mango and the Shade* for six
different values in a row.

Where invention survives, it is fenced. `story.invent()` writes a whole story
**before a word is spoken**, then freezes it, then puts it through two gates:
`_usable()` for shape and `_coherent()` for whether the ending follows and the
value is actually taught. Both fail closed to a written story.

---

## 7. The three C's in code

**Every session opens as a conversation** — hello, ChuChu's own news, a
question about him (the Communication opener). The dimension no longer chooses
the opening; `dimensions.next_one()` — never the same twice running, state on
disk — chooses what ChuChu **drives with when the talk runs dry**: his turn has
no topic (≤3 words or "nothing/dunno", not a question, not a greeting), nothing
is owed, no story is running. At most once a session:

| Driver | Brings | Then |
|---|---|---|
| **Curiosity** | `curiosity.pick()` → a wonder, and he is deliberately **not told** | his guess arrives → the true answer handed over verbatim |
| **Character** | `story.offer()` — the story **named and offered**, started only on his yes | beats with questions, the retell, he says what it means |
| **Communication** | a story offer too — "if no topics, drive with short stories" is the parent's spec | as above |

One story a day (`story.told_today`); a second dry patch after a story gets a
wonder instead. Greetings are never content: `story.is_greeting()` turns get a
hello back and consume nothing — his "hai" was once swallowed as beat one's
answer. If he fills the session himself, the dimension never appears, and that
is the best outcome, not a failure.

---

## 8. Prompts

All 14 live in `prompts/` as `.md`, loaded by `server/prompts.py`:

```
character/system     curiosity/ask · tell        story/invent · check · reply
communication/open   communication/follow        vision/look · react
breaks/farewell      memory/extract              review/learning · safety
```

`prompts.get("curiosity/ask", question=…)` reads, caches and formats. It
**raises** on a missing file or an unfilled placeholder — a model handed a prompt
with `{question}` still in it does not error, it answers plausibly and wrongly.
`POST /api/reload` drops the cache, so editing what ChuChu says needs no restart.

A test asserts **no `.py` file still holds a prompt**. It caught two on the day it
was written.

---

## 9. Design decisions worth knowing

**Models load once and stay warm.** `/api/reload` re-reads `config.py` and
mutates the existing `Config` *in place*, so live sessions see new values without
a model reload.

**Guards live where paths converge.** `speakable()` strips emoji, markdown and
`<think>` in `llm.py` because every path calls the LLM. `_retime()` applies in
both `synthesize()` and the streaming yield. `_send_audio()` is the single choke
point for outgoing audio. `_speak()` is the single way to say anything.

**Counting and judgement are separated everywhere they meet.** The digest counts
minutes and questions in plain Python; everything else is a model reading the
week, shown below a line that says so.

**Attribution is enforced in code.** `_by_speaker()` drops any "he explained"
quote the child did not say. Attribution across a long two-speaker transcript is
beyond a small model however the prompt is worded, and a quote on the wrong
speaker inverts the meaning rather than adding noise.

**Shared models are lock-guarded.** whisper.cpp is not thread-safe: a second
client connecting mid-turn aborted the whole process. STT and TTS both hold a
lock now.

**A photo never touches the disk.** `vision.py` holds the JPEG for one call; only
the description reaches the transcript, tagged `[showed a picture: …]`. A test
asserts the module contains no filesystem calls at all.

**Assets are versioned by mtime.** `Cache-Control: no-store` was not enough —
Chrome ran a stale `websocket.js` in a brand-new tab with the header set and the
file changed on disk. A changed URL is the only invalidation a browser cannot
ignore, and mtime means nothing to remember to bump.

---

## 10. Known, unfixed

**The voice re-generates per sentence.** Qwen3-TTS VoiceDesign builds the voice
from the text description on *every call*, and the app synthesises sentence by
sentence so audio can start early. Two sentences in one reply are therefore two
independent generations of the same description, and the difference is audible —
Thrinetra's father noticed before we did. Measured: 7.0s + 6.2s as two calls
against 14.8s as one. Fixing it means either one call per reply (first audio goes
from 0.6s to several seconds — too slow) or **reference-audio cloning**, which
locks the speaker and keeps streaming. Cloning is the right fix.

**Memory has no provenance, confidence, decay or correction.** A misheard uncle's
name and a photo caption fossilised into a fact are both in `memory.json` today.
The parent can now edit and delete facts from `/parent`, which makes it
survivable; the tagged, self-correcting version is still to build.

**Invented stories are weaker than the written ones.** They pass both gates but
the causality is thin. Invention is deliberately the backstop, not the source.

---

## 11. Bugs that cost real time — do not re-discover these

1. **Auth middleware missed the WebSocket.** `@app.middleware("http")` only sees
   `scope["type"] == "http"`. Every HTTP test passed while `/ws` was wide open —
   and `/ws` is the route that writes to memory. Locked by `tests/test_auth.py`.
2. **`add_middleware()` after `uvicorn.run()`.** It blocks forever, so the real
   server never registered the gate. **Unit tests cannot catch this** — importing
   the module skips `__main__`.
3. **Barge-in cancelled every reply.** `SPEAKING` is set before the LLM runs but
   audio leaves 2–3s later, and the client was not yet muting its mic. Armed only
   after audio has actually been sent.
4. **The TTS dropdown overrode the server config** from one tap away from a
   7-year-old. He switched it to XTTS and the app went silent for an evening.
5. **ngrok domain and authtoken on different accounts** → `ERR_NGROK_320`.
6. **Restarting too fast 404s the tunnel** — the old agent holds the domain for a
   few seconds. `start.sh` retries three times.
7. **The review model quoted ChuChu as if it were the child.** Enforced away.
8. **A prompt's own example came back as its answer.** Four times.
9. **A UI rewrite dropped two `<script>` tags.** The page rendered perfectly and
   ignored every tap. **A screenshot cannot tell the difference.**
10. **`<link rel="manifest">` is fetched without credentials** — TokenGate 404'd
    it on every load, silently degrading Add to Home Screen.
11. **Two clients at once killed the server.** `GGML_ASSERT(!sched->is_alloc)`.
12. **The mic button disabled itself on disconnect** and locked him out.
13. **The opening line and picture reaction could not be interrupted** — awaited
    inline, blocking the receive loop.
14. **Raising the pause window broke `smoke_talk.py`**, which sent a hardcoded
    1.28s tail. It reported "no audio", which reads exactly like broken TTS.

The common thread: **each component was correct; the seam between them was not.**
Hence `tools/smoke_talk.py`, which pushes real audio at the running server.

---

## 12. Operating it

```sh
./start.sh                                                        # server + tunnel
curl -X POST "localhost:8080/api/reload?k=$(cat .jugnu-token)"    # config + prompts
.venv/bin/python tools/smoke_talk.py /tmp/q.wav                   # prove the pipeline
.venv/bin/python -m server.review                                 # the week, as JSON
.venv/bin/python -m pytest -q                                     # 164 tests
```

`/parent?k=…` is the digest: the week, the topic picker, and the memory editor.

**`ACCESS_TOKEN` must be set** or the auth gate silently turns off. `start.sh`
does it; a bare `python -m server.main` does not.

**Verify at the destination, not the source.** Four of the bugs above lived
exactly in that gap. `curl` the running server; drive the real button.
