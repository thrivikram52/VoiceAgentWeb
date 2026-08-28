# Jugnu — requirements

*Last updated 2026-08-28. Written to survive a gap of months: it records not just
what was decided but why, and which decisions were reversed after evidence.*

## What this is

A voice companion for **Thrinetra, aged 7**. He talks, a character called **Jugnu**
talks back. Everything runs on his father's Mac; the phone is a thin client.

The motivation: he spends his screen time on games and short-form video. The bet is
that a character he *talks to* can hold his attention and eventually teach him
something.

## Scope

### Phase 1 — the current build
- **Audio only.** No video, no animated character yet.
- **English only.** He is fluent; Parakeet/Whisper and every good on-device TTS are
  strongest in English, and there is no usable on-device Telugu kid voice.
- **Open-ended chat** with a character. **No curriculum, no parent-set targets yet** —
  deliberately deferred (see Deferred below).
- **One user**, one child, one Mac. Not a product for other families.
- Phase 1 tests **whether he bonds with the character**, not whether he learns.
  Attachment is the prerequisite for everything else; if it fails, no curriculum
  design would have saved it.

### Explicitly out of scope
- App Store distribution.
- Multi-child or multi-family support, accounts, parent dashboards.
- Screen-time enforcement. Tried and rejected: attraction only, for now.

## Requirements

### Hard
| # | Requirement | Why |
|---|---|---|
| R1 | The voice must sound like a child | Non-negotiable from the outset. Drove every technical choice. |
| R2 | Utterances stay short (1–2 sentences) | There is no barge-in on the native path, and a 7-year-old will not sit through a monologue. Enforced in prompt, `max_tokens`, and code. |
| R3 | Every conversation is logged where a parent can read it | A system prompt is a request, not a guarantee. The transcript is the only real oversight this system has. |
| R4 | Child-safety guardrails in the system prompt | Redirect to parents rather than refuse flatly; never ask for personal details; never suggest keeping secrets from parents. |
| R5 | Nothing on a public URL without a shared secret | `memory.json` feeds the system prompt, so an unauthenticated stranger could shape what Jugnu says to a child the next day. |
| R6 | It must still work tomorrow | Anything that expires on a timer (7-day certs, rotating URLs) works against a companion whose premise is *he comes back*. |

### Soft
- Response latency low enough not to lose him. Currently ~3.4s; filled with sound
  design rather than optimised further.
- Jugnu remembers him between sessions.
- Speech paced so a 7-year-old can follow (`tts_speed = 0.92`).

## Decisions, including the reversals

| Decision | Outcome | Why |
|---|---|---|
| Fully on-device on the iPhone | **Reversed** | Relaxing it unlocked the kid voice, which was the non-negotiable. The Mac is the server. |
| Rent cloud GPU | **Reversed** | The Mac is an M2 Max. Renting was slower (40s+ cold starts), costlier, and worse. |
| Claude API for the LLM | **Reversed** | User chose open-source/local. ~$3/month saved; privacy and offline gained. |
| No barge-in (too expensive) | **Reversed** | VoiceAgentWeb already had it, tuned across four commits. The cost had already been paid. |
| Push-to-talk walkie-talkie | **Reversed** | VAD already existed; hands-free is closer to how a child actually talks. |
| Write a new server | **Reversed** | `VoiceAgentWeb` already existed and was better. Should have asked before writing code. |
| Native iOS app | **Parked** | Compiles clean, committed. PWA does everything phase 1 needs, with no signing and no 7-day expiry. |
| PWA as the client | **Current** | Everything that gets iterated on is server-side; the client is a shell. |

### The voice
Chosen by ear from **21 candidate voice designs** (see `VoiceAgentIphone/voicelab`),
narrowed in three rounds, then re-paced after the winner turned out to talk too fast —
its own description said *"Talks fast."*

Final: an excitable 7-year-old firefly, high-pitched, giggly, `tts_speed = 0.92`.

Nothing imitates a real person or a copyrighted character. The descriptions are
archetypes, which is both safer and sufficient — most children's media uses adult
actors performing kid voices anyway.

## Deferred

- **Parent-set learning targets.** The original point of the project. Deferred by the
  user until the character works. "Teach" is currently undefined in the code.
- **Personality shaping.** An outcome, not a feature. Not in the build.
- **Visual character** (phase 2). A PWA can do this well — Canvas/WebGL, 60fps.
- **Sound design.** Music beds and stings. Doubles as latency cover: the ~3s wait
  becomes character rather than dead air.
- **Voice #5** (`gubbi`) — left blank in `voice_test.py` for the father to write.

## Open questions

1. Does Jugnu need to keep talking with the screen off? **This alone decides
   PWA vs native.** Answerable only by watching Thrinetra use it.
2. Does his speech get transcribed accurately? Child ASR is materially worse than
   adult. Watch the transcripts.
3. Does the voice stay consistent across separate utterances? VoiceDesign re-derives
   the voice per call. If it drifts, the fix is reference-audio cloning.
