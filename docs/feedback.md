# CURIO — what Thrinetra said

The running record of feedback from the seven-year-old this is built for, and
what changed because of it.

He is the only real test. Nobody in this project can judge whether ChuChu is too
fast, too sharp, or too interrupting — those are facts about his ears and his
speech, not about the code. So every entry here outranks any opinion of mine, and
anything reversed for his sake stays reversed.

**How to add an entry:** date it, quote him as closely as possible, name the knob
it maps to, and record whether it is fixed or still open. A complaint with no
knob named is still worth writing down — finding the knob is our job.

---

## 2026-11-11 — "whatever question he asks, it shall just answer and engage"

The parent: *"Right now workflow is difficult and Thrinetra is not happy with
the bot, make it simple, he loved the voice."* His 15 Sept session showed four
things, and each mapped to a knob:

| | |
|---|---|
| Questions handed back | Homework help got "What are you working on?" / "What problem?" / "What numbers?". The character sheet is rewritten around one rule: the real answer in the first sentence, then one open question on his subject. Cap raised from 2 sentences to 3 |
| "Toy cars" unasked, twice | Came from remembered facts riding in every prompt. **Memory is off**: nothing is loaded into the session and nothing is extracted at the end. `memory.json` stays on disk, unused |
| The 10-minute goodbye | **Removed.** ChuChu never ends the talk himself |
| His first words lost | Turns arrived as "you. I am currently doing my homework". The browser muted the mic for 1.5 s after ChuChu stopped speaking. Now 400 ms. **Open:** not yet heard on his phone — if ChuChu starts answering his own echo, raise it to 700 |

Kept: the voice pipeline, interrupts, the checked facts bank, hearts, camera,
transcripts.

One finding from testing: invited to add "a surprising fact", qwen3:8b said
"elephant" has fifteen letters. The sheet now forbids volunteered facts.

---

## 2026-09-06 — "previous memory you can remove... still I can hear some stories"

The "stories" had two remaining sources, neither the story engine:

| | |
|---|---|
| Memory | 12 accumulated facts, full of junk — "has a backpack" three ways, "talks to his imaginary friend" (ChuChu himself, fossilised as a fact), "learning to count to ten". ChuChu volunteered them unprompted ("did you see that red leaf on your backpack?"). **Cleared** (git keeps the history). When memory regrows, a new rule rides with it: mention a fact only when it fits what he just said |
| Anecdotes | The character sheet's "YOU HAVE YOUR OWN LIFE" paragraph made ChuChu narrate squirrel adventures every session. Removed — replaced with: no tales unless he asks, a reply is not a story |

---

## 2026-09-06 — "review the full code and all the prompts, it's saying something"

A line-by-line review of every speaking path and every prompt. Three real
finds, all of them ChuChu "saying something" that was not a greeting or a reply:

| | |
|---|---|
| Topic steering | Every conversation carried a hidden block: "THIS WEEK you are quietly curious about {topic}... how to bring it up". Objective logic by the back door — removed. The topic now only colours the goodbye errand |
| Unfilled prompt | The character sheet reached the model with `{child}`, `{age}` and the pronouns **still as braces** — unfilled since the multi-child migration. ChuChu was improvising who he was talking to. Filled per child now, locked by a test |
| Suppressed hello | A reopen within 2 minutes was treated as "same conversation" and got **no greeting** — so he spoke into silence and ChuChu's first words were a chat reply. Now every open greets; only the socket-storm (seconds) is deduplicated |

Also removed: the "END THE TALK YOURSELF" instruction (unprompted endings are
an agenda; the 10-minute goodbye covers leaving), and the last dead content
(the adventures list that fed a deleted opener).

---

## 2026-09-06 — "not fully satisfied. Remove all the complex logic. I love the voice"

The final word on simplification: *"remove the objective logic, just interact
with Thrinetra... remove all the complex logic, keep it as simple as possible.
I love the voice, just retain the voice related stuff."*

The session is now exactly this: **a written greeting with his name, then his
words → a checked answer if the facts bank has one, otherwise free
conversation.** The story machinery (beats, retells, dwell, bridges,
wants-story detection) is fully disconnected from the session — if he asks for
a story, ChuChu tells one conversationally like any friend. The modules and
content banks stay on disk, tested, for building back one proven piece at a
time. Kept: the voice pipeline untouched, interrupts, memory, facts bank,
hearts, camera, the 10-minute goodbye, transcripts.

Proven live, not by status code: three simultaneous sockets → one greeting and
two silences; a real spoken turn through `smoke_talk.py` → "I raced along the
fence and hid in a flowerpot..." with 9.8s of ChuChu's voice back.

---

## 2026-09-06 — "something is wrong. again it started with story. Keep it simple."

Two findings, one embarrassing and one structural.

**The embarrassing one:** three successive "restarts" were silent no-ops —
`pkill -f "python -m server.main"` matches nothing because the process binary is
capital-P `Python`, each new server died on a busy port inside nohup, and the
day-old process kept serving. Every fix since the 5th evening was committed,
"verified" with a 200, and **never actually running**. The transcript at 21:49
(three stacked openings with no user turn between — a greeting, a story beat, a
wonder) was three simultaneous PWA sockets racing the reconnect check on that
old code. Restarts are by PID now, and verification is a real WebSocket test
asserting what ChuChu says, not a status code.

**The structural one, on the parent's direction:** *"Remove the logic related
to bot objective. Just start with hai Thrinetra. Keep it simple and interactive
— we can build on top of it."* Done:

| | |
|---|---|
| Opening | A written greeting with his name. Nothing else. Then ChuChu listens |
| Removed | Dimension rotation at open, the dry-talk driver, story offers, wonder openers, the his-day opener |
| Kept | Free conversation (with memory), the facts bank, stories **when he asks**, dwell + bridges, greeting guards, interrupts, the 10-minute goodbye |
| Race | The reconnect check is now atomic in-process — three simultaneous sockets get one greeting and two silences, proven live |

The banks (100 wonders, 18 stories, rotation) stay on disk, disconnected —
they return one at a time, on top of a conversation that provably works.

---

## 2026-09-05 — "it started the story; my kid said hai; it assumed something else"

The session opened by launching straight into a story — no hello, no consent.
He said "hai" and, being one word and not a question, it slipped past every
guard and was consumed as the answer to beat one: the story stepped forward
over his greeting. Directive: *"First objective, talk to him. If no topics, bot
shall drive with short stories."*

| | |
|---|---|
| Opening | Every session now opens as a conversation — hello, ChuChu's own news, a question about him. Never content |
| Driver | The dimension deploys only when the talk runs **dry** (≤3 words or "nothing/dunno", not a question, not a greeting), once per session |
| Offer | A story is **offered by name** ("I have a story — The Thirsty Crow! Want to hear it?") and starts only on his yes. "Haan" counts as yes now |
| Greetings | `story.is_greeting()`: a turn that is only a hello gets a hello back — it never advances a beat, never counts as a guess at a wonder, never kills an open offer |
| Found | `story.offer()` and `told_today()` (one story a day) both had **zero production callers** — orphaned features. The new driver uses both |

**Same evening, second report:** *"First opening session, it has to greet — Hi
Thrinetra or hello Thrinetra."* The transcript at 21:30 confirmed it: the
opener prompt said "say hello" and the model skipped it — he got a nut-cracking
anecdote with no greeting on the front. And a re-tap right after an opener read
as a new conversation, stacking a second opening (once, a story) on the first.

| | |
|---|---|
| Greeting | **Written in code** (`dimensions.GREETINGS`), his name in it, spoken as the guaranteed first sentence. The model is told it has already said hello |
| Clock | `breaks.touch()` after the opener — ChuChu speaking makes the conversation live, so a re-tap within 2 minutes stays silent instead of reopening |

---

## 2026-09-05 — "it chases its objective and misses what he's asking"

From the parent, watching: *"Just like adults — after answering kid questions,
you have to ask him and slowly talk about the new topics and your objectives."*
The flow answered him and resumed the story **in the same breath, every turn** —
one sentence of acknowledgment with the next beat bolted on.

| | |
|---|---|
| Dwell | A digression now keeps the floor for a **whole turn** — free chat stays on his subject, the story waits one turn longer |
| Bridge | The story returns with a written line (`story.BRIDGES`), never a jump. He can call it back sooner by asking |
| Prompt | `character/system`: after answering, STAY on his subject; return to your own topic gently, never with a jump |
| Echo | The name-guard's quoted example ("little mouse friend…") came back **verbatim** as ChuChu's reply — measured twice in the eval. Replaced with an instruction; eval went 6/8 → **8/8** |
| Found | Two call sites lost `kid` in the multi-child migration: the 10-minute goodbye and "tell me a story" have both been **crashing silently** since. Fixed, seam-guarded by a test |
| Bank | "Hanuman's son?" produced "Laav" (Rama's son). Added the checked answer (Makardhwaja) |

---

## 2026-08-30 — "who are Lord Ganesha's friends?"

He asked six times, while a story was running, and got the crow and the pot every
time. When the flow was fixed he got three different wrong answers instead:
"Brahma and Vishnu", then "a mouse friend named Murugan" (Murugan is his
brother), then "snake, monkey and elephant".

He already knew the answer — Mushika and Nandi. He wanted to hear it back.

| | |
|---|---|
| Flow | The "he changed the subject" check could not run during a story. Now runs first, before everything |
| Instructions | "Don't talk about the story" has no question mark and was ignored. Steering words count now |
| Reconnects | Four openings in three minutes. A reconnect within 2 minutes is the same conversation |
| Order | The reply led with squirrel chatter. The answer comes first now, in the first sentence |
| **Facts** | **`server/facts.py`** — 30 checked answers about Ganesha, the Ramayana and Krishna. ChuChu says them; he is never the source |
| Mishearing | Whisper heard "Ganache". Known mishearings are corrected before the lookup |

Verified through the real pipeline, with a story running:

> **HIM:** I am asking about Lord Ganesha friends. Do not talk about the story.
> **CHUCHU:** You got it right! Mushika is Ganesha's little mouse friend, and
> Nandi is Shiva's bull. Kartikeya has a peacock. Can you draw Mushika carrying
> Ganesha?

**The lesson, for the sixth time:** a local 8B model is fluent about a subject and
unreliable about its details. Anything a child might repeat at school gets
written down and checked.

---

## 2026-08-29 — voice and interruption

Three things, given through his father after using the app.

### 1. "Voice is too fast" — *still open, second attempt shipped*

Reported once before and it was changed then; he says it is **still** too fast.

| | |
|---|---|
| Knob | `config.tts_speed` — phase-vocoder time-stretch, pitch preserved |
| Was | 1.0 → 0.92 (first attempt, on his earlier complaint) |
| Now | **0.85** |
| Ceiling | Below ~0.80 `atempo` smears consonants and he starts to sound slurred. If 0.85 is still fast, the fix is the voice description, not this number. |

### 2. "Bot started responding while I was still talking" — *fixed*

The most important of the three. He speaks slowly and pauses between sentences;
ChuChu treated the first pause as his turn ending and talked over him.

| | |
|---|---|
| Knob | `config.silence_duration_ms` — how long he may go quiet before we decide he has finished |
| Was | 500ms — a sensible default for an adult dictating, wrong for a child thinking |
| Now | **1400ms** |
| Trade | Every reply now waits ~0.9s longer. That is the cheaper mistake: waiting is boring, being interrupted is rejecting. |

Raise it further if he is still cut off. **His pauses decide this number, not our
latency budget.**

### 3. "Voice is too sharp — can it have an Indian accent?" — *candidates ready, his pick pending*

The shipped description ends "Very high pitched and playful", and that phrase is
what makes it shrill through a phone speaker.

Six candidates in `VoiceAgentIphone/voicelab/pick7/`, lettered A–F with the key
in `KEY.txt`. **B is the current voice** — in the set on purpose, so a preference
means something. Two axes are varied: softness, and Indian accent.

Generated at speed 0.85 through the same `atempo` the server uses, so what he
hears in the taste test is what he will hear in the app. (This was a real gap
before: the lab generated at bf16 and full speed while the app shipped 8-bit at
0.92.)

Play them without naming them. Whatever he picks goes into
`config.qwen3_voice_instruct`.

**Softened, shipped.** `qwen3_voice_instruct` no longer says "Very high pitched"
— that phrase was the sharpness. Live now is voicelab's **`chuchu_s2`**: warm,
rounded, slightly breathy, medium pitch. Three levels exist so this is a dial and
not a guess:

| | |
|---|---|
| `chuchu_s1` | a nudge softer, keeps more of the excitable edge |
| `chuchu_s2` | **shipped** |
| `chuchu_s3` | hushed and breathy; past this he stops sounding like a squirrel |

Regenerate: `voice_test.py --only chuchu_s1,chuchu_s2,chuchu_s3 --short --speed 0.85`.
Changing between them is a `config.py` edit plus `POST /api/reload` — no restart,
no model reload. The Indian-accent candidates (A–F) are still unjudged.

### 4. "No voice from bot" — *fixed, and the cause is worth knowing*

Reported the same evening. ChuChu was completely silent.

Nothing was wrong with the voice. The TTS engine picker behind the gear on his
screen had been tapped: the phone POSTed `/api/tts/load` with `piper`, then
`xtts`. That switch is **global and sticky** — every session afterwards used the
wrong engine until the server restarted, and nothing anywhere said so.

Two fixes, because there were two faults:

- **The picker is gone from his screen.** Choosing a voice engine is a
  server-side decision. It has no business sitting one tap from a 7-year-old.
  `config.tts_engine` is the only authority; use `curl /api/tts/load` to compare.
- **A mismatched engine now logs a warning on every connection**, so the next
  time something like this happens it is one `grep` rather than an evening.

A separate self-inflicted version of the same bug: raising the pause window to
1400ms broke `tools/smoke_talk.py`, which sent a hardcoded 1.28s of trailing
silence — under the new threshold, so the VAD never ended the utterance and the
test reported "no audio". It reads exactly like broken TTS. The tail is computed
from the config now.

---

## Earlier — reported by his father, watching him use it

| | |
|---|---|
| Voice too fast | First report. `tts_speed` 1.0 → 0.92. Not enough — see above. |
| Kids voice is non-negotiable | Drove the whole architecture. "Fully on-device" was dropped so a real kid voice was possible; that trade is the reason any of this works. |
| Can't read fast at 7 | No transcript on the kid's screen. The squirrel carries state in motion instead of words. |
| Rejected the points-and-jars reward | Explicitly did not want a rewards mechanic. Not built, and not to be reintroduced. |

---

## Open questions only he can answer

1. Does ChuChu need to keep talking with the screen off? Decides PWA vs native.
2. Is his speech transcribed accurately? Child ASR is materially worse than adult
   — watch `transcripts/`.
3. Does the voice stay consistent between utterances, or drift?
4. Does the weekly topic land, or does it feel like a lesson?
5. Does he ever bring the topic up first? That is the headline number on the
   parent digest, and it is the only cheap evidence that any of this teaches.
