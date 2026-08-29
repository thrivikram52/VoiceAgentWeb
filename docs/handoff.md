# Handoff — ChuChu

*Written 2026-08-28. Read `requirements.md` and `architecture.md` first; this file
covers only where things stand and what to do next.*

## Where we are

Working end to end. A 7-year-old can open a home-screen app on an iPhone, talk to a
palm squirrel called ChuChu, and be answered in a kid voice — all running on the Mac.

Branch: **`jugnu-kids-bot`** in `VoiceAgentWeb`. `main` untouched. 36 tests passing.

```sh
cd ~/Workspace/HobbyProjects/VoiceAgentWeb && ./start.sh
```

Phone: `https://overdrawn-province-emu.ngrok-free.dev/?k=<.jugnu-token>`

## Done

| | |
|---|---|
| Voice | ChuChu, chosen by ear from 21 candidates, re-paced to `tts_speed 0.92` |
| Character | Clever and accurate, answers properly then asks what HE thinks. Has his own life, ends the session himself |
| Weekly topic | `server/topic.py`. 10 topics, 7-day arc, ~⅓ of talk. Currently set to Ramayana |
| Memory | `memory.json`, 12 facts max, filtered so ChuChu's own chatter cannot be stored as facts about the child |
| Transcripts | `transcripts/YYYY-MM-DD.jsonl`, both sides, timestamped |
| Auth | Shared token gates HTTP **and** WebSocket. 10 regression tests |
| Kid UI | The squirrel is the whole interface. State in motion, not words |
| PWA | Manifest, squirrel icon, standalone, safe-area handled |
| Weekly review | `server/review.py`. Counting exact, judgement by `qwen3:8b`, ~15s |
| Parent digest | `/parent`, same token. Headline is unprompted mentions. Topic picker writes through |
| Iteration | `./start.sh`, `POST /api/reload`, `tools/smoke_talk.py` |
| Native iOS | Written, compiles clean, **parked** — PWA is the client |

## Next, in order

1. **Eval script** (task #8) — a dozen canned kid utterances through the LLM so a
   prompt change is judged in 30s on identical inputs.
2. **Sound design** — a thinking sting to cover the ~3s wait, and a sparkle on a
   right answer. Audio reward beats visual in an audio-first app.
3. **Off-screen missions** — the mechanic that makes the screen a launcher for real
   play rather than a destination. Highest-value idea not yet built.

The digest cannot be judged on the transcripts it has: they are my own test
babble ("can you hear me"), not a child talking. Do not tune those prompts
further until there is a real week in `transcripts/` — the structural guards are
in, the wording is fitted to noise.

## Things that will bite you

- **Verify at the destination, not the source.** Three bugs hid in exactly that gap:
  auth middleware that passed every test while `/ws` was open; `add_middleware()`
  below `uvicorn.run()` so the real server never registered it; a CSS fix that was
  correct on the server and cached on the phone. `curl` the running server, and
  hard-reload the phone.
- **`ACCESS_TOKEN` must be set** or the auth gate silently turns off. `start.sh`
  does it; a bare `python -m server.main` does not.
- **ngrok domain and authtoken must be the same account** (`thrivikram52@gmail.com`),
  or the tunnel dies with `ERR_NGROK_320`.
- **Every memory fact rides in the system prompt on every turn.** 20 junk facts cost
  2.5s per reply. Read `memory.json` occasionally.
- **The wire protocol is implemented twice** — `frontend/js/websocket.js` and
  `Jugnu/Sources/VoiceClient.swift`. Nothing catches drift but runtime.
- **A judgement prompt's example comes back as its answer.** Describe the bar;
  never write a quotable sentence into a prompt that asks for quotes.
- **Restarting the stack too fast 404s the tunnel** — the old ngrok agent holds
  the domain for a few seconds. `start.sh` retries; if you kill things by hand,
  wait ten seconds before starting again.
- **The authtoken in the git history / chat should be rotated.**

## Open questions only Thrinetra can answer

1. Does ChuChu need to keep talking with the screen off? Decides PWA vs native.
2. Is his speech transcribed accurately? Child ASR is materially worse than adult —
   watch the transcripts.
3. Does the voice stay consistent across utterances? If it drifts, the fix is
   reference-audio cloning.
4. Does the weekly topic actually land, or does it feel like a lesson?
