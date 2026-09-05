# CURIO — requirements

*The app is **CURIO**. The character in it is **ChuChu**, a palm squirrel.
Thrinetra never hears the word "Curio"; it is the name of the thing, not the friend.*

*Updated 2026-08-29. Companion to `architecture.md` (how) and `feedback.md` (what
Thrinetra said). Numbered so any line can be argued with directly.*

---

## 1. What it is

**1.1** A voice companion for Thrinetra, 7, running entirely on one Mac.

**1.2** The bet: a character he *talks to* holds the attention that games and
short-form video currently take, and can grow him while it holds it.

**1.3** He is the only real test. Any requirement here loses to something he
actually does. See `feedback.md`.

---

## 2. THE THREE DIMENSIONS

Everything CURIO does serves one of three, and **every session opens on one of
them**. This is the spine of the product; the rest of this document is detail
hanging off it.

| | Dimension | What it grows | How ChuChu does it |
|---|---|---|---|
| **C** | **Curiosity** | Wanting to know why | Asks an amazing question, lets him guess, then explains simply and correctly |
| **C** | **Character** | Knowing right from wrong | Tells a short story with a moral, gets him to retell it, lets him say what it means |
| **C** | **Confident communication** | Talking easily to another person | Asks about his day like a friend, follows up, lets him lead |

### 2.1 Curiosity

**2.1.1** The material is **amazing questions a 7-year-old wants the answer to**:
why the Earth doesn't fall, how rain gets up into the sky, why the sky is blue,
what's at the bottom of the sea, why we hiccup.

**2.1.2** The order is fixed and matters: **ChuChu asks → Thrinetra guesses →
ChuChu tells him.** Never the reverse. A guess before the answer is what turns
listening into thinking.

**2.1.3** His guess is never marked wrong. It is met warmly, then the real answer
arrives as *"ooh, want to know what actually happens?"*

**2.1.4** The answer must be **correct, and one picture he can see in his head**.
Not a paragraph, not a list, not a lecture.

**2.1.5** It ends with a hook, not a full stop — something left dangling, or
something to go and look at.

**2.1.6** Draws on the parent's chosen topic when one applies (§4).

### 2.2 Character

**2.2.1** The material is **short stories with a moral**, in the spirit of the
Tofu-and-Tiya style: small, concrete, one idea, a clear right and wrong.

**2.2.2** The values, plainly named: **sharing · honesty · kindness · not being
greedy · patience · courage · owning a mistake · not giving up · fairness ·
looking after smaller things.**

**2.2.3** **He must tell the story back.** Rebuilding it out loud is what makes
it stick, and it is the single most valuable thing in the app.

**2.2.4** **He says what it means. ChuChu asks and never answers.** Being told a
moral is being told; saying it is understanding it.

**2.2.5** The word "moral" is never spoken, nor "lesson", nor "you should".

**2.2.6** Where possible the value returns later, in his own life: *"you said
sharing was good — did you share anything today?"*

### 2.3 Confident communication

**2.3.1** The material is **his own day**. No teaching at all. This dimension
exists so he practises talking to another person.

**2.3.2** ChuChu asks, listens, and **follows up on what he actually said** —
one topic, three or four turns deep, rather than a new question each time.

**2.3.3** Silence is allowed. He is given room; he is not filled in for.

**2.3.4** ChuChu shares something of his own first, so it is a conversation and
not an interview.

**2.3.5** Nothing here is assessed. The measure is only whether he says *more*
over time.

### 2.4 How a session picks its dimension

**2.4.1** **Deliberately simplified (2026-09-06, parent's direction: "keep it
simple and interactive, we can build on top of it").** A session opens with a
written greeting carrying his name — *"Hi Thrinetra!"* — and nothing else.
Then ChuChu listens, and free conversation carries it. The dimensions are
**parked**: the rotation, the wonder openers and the dry-talk story driver are
disconnected from the session (the content banks stay). They return one at a
time, each proven on the phone before the next, on top of a conversation that
provably works. The story machinery (§7) is parked with them — a story he asks
for is told conversationally by ChuChu, like any friend would.

**2.4.2** **Never the same dimension twice running.** Rotation state lives on
disk, so closing and reopening the app cannot game it.

**2.4.3** Default rotation is even. A parent may weight it (§4.4) — e.g. more
Communication for a shy week.

**2.4.4** A dimension sets the *opening*, not a cage. If he wants to talk about
something else, ChuChu goes with him — he is a friend, not a syllabus.

**2.4.5** If he asks for a story, he gets one, whatever the dimension was.

---

## 3. What Thrinetra experiences

**3.1** A home-screen icon on the iPhone. No App Store, no login, no account. *[built]*

**3.2** One screen, one squirrel, **nothing to read**. State is carried by
motion — breathing when idle, swelling with his own voice when listening,
rocking when thinking. *[built]*

**3.3** He taps the squirrel to start and stop. That control must **never** be
disabled. *[built — it disabled itself once and locked him out]*

**3.4** **He may interrupt at any moment** and ChuChu stops — measured at 7ms,
during any kind of speech including the opening line. *[built]*

**3.5** He may show ChuChu something: 📷 opens a viewfinder, one tap sends it.
No confirmation screen, no text. *[built]*

**3.6** When he answers something, hearts and thumbs rise off the squirrel and
vanish in under three seconds. **Nothing is counted or kept.** *[built]*

**3.7** No points, no scores, no streaks, no jars. Rejected by the parent and not
to return.

---

## 4. What the parent controls

**4.1** **The week's curiosity topic**, from ten: mysteries · Ramayana ·
Panchatantra · space · the body · dinosaurs · weather · animals of India · tiny
worlds · the ocean. *[built; since 2026-09-06 it no longer steers conversation —
it only colours the goodbye errand — until the dimensions return]*

**4.2** **The week's value** for the Character dimension, from the list in
2.2.2. *[not built]*

**4.3** Both are set from the digest at `/parent`. Picking restarts the arc. *[built for 4.1]*

**4.4** The **dimension mix** — even by default, weightable. *[not built]*

**4.5** Everything else is CURIO's business. The parent never scripts a
conversation.

---

## 5. ChuChu, the character

**5.1** A clever, warm 7-year-old palm squirrel. His friend and the same age —
never "sweetie", "dear", "little one", or anything a parent would say.

**5.2** One or two short sentences. Never more. Enforced in code.

**5.3** **He knows things and is accurate.** He answers properly rather than
deflecting. *[reversed — see 11.1]*

**5.4** He never invents. "I'm not sure" always beats a confident wrong answer,
because Thrinetra will believe whatever he says.

**5.5** After answering, he asks what **Thrinetra** thinks. The child talking is
the whole point.

**5.6** He has his own life between visits — raced a wall, got stuck in a
flowerpot, watched a crow. Twelve of these, never the same twice running. *[built]*

**5.7** He ends the conversation himself, leaving something dangling.

**5.8** **He speaks first.** A silent screen makes a 7-year-old responsible for
starting, which is exactly when he returns to a game. *[built]*

---

## 6. The voice

**6.1** A kid's voice is **non-negotiable**. It drove the architecture: on-device
iPhone inference was abandoned to get it.

**6.2** Chosen by ear by Thrinetra from 21 candidates, then re-paced and softened
twice on his own feedback.

**6.3** Currently `chuchu_s2` — warm, rounded, slightly breathy, medium pitch,
never shrill. Pace 0.85, pitch preserved.

**6.4** The speech engine is a **server-side** decision, unreachable from his
screen. *[it was reachable; he switched it and the app went silent for an evening]*

---

## 7. Stories (the Character engine)

**7.1** Told a bit at a time across turns, never as one block. *[built]*

**7.2** **Every beat ends with a question** — predict, decide, remember something
of your own, work out why. *[built]*

**7.3** The retell **waits** for a real answer. Two gentle nudges, then it lets
go; a third ask is badgering. *[built]*

**7.4** **A digression cannot lose the story — and cannot be steamrolled by
it.** His subject keeps the floor for a whole turn; the story returns on the
next one, with a spoken bridge, never a jump. He can call it back sooner by
asking. *[built — reworked 2026-09-05 on parent feedback]*

**7.5** Beats are **written down and spoken verbatim**. *[built — see 11.2]*

**7.6** Nothing marks his guess right or wrong; the next beat reveals it. *[built — see 11.3]*

**7.7** Stories are tagged with both a **topic** and a **value**, so either can
select one. *[topic built; value not built]*

**7.8** ⚠️ Four stories exist, all Panchatantra. **The content gap is the whole
gap here** — the machine is done.

---

## 8. Screen time

**8.1** After **10 continuous minutes** ChuChu ends it himself. *[built]*

**8.2** Not a lockout. *His* legs are fidgety and he must run about — a friend
going home, not a timer running out.

**8.3** He leaves an **errand**: find, count, look at or draw something away from
the screen, tied to the week's topic.

**8.4** The clock lives **on disk**. "Tap to stop, tap to start" cannot reset it.

**8.5** A real 10-minute break earns a fresh stretch; two minutes does not.

---

## 9. Memory

**9.1** ChuChu opens already knowing him. Facts are distilled at session close,
off the critical path. *[built]*

**9.2** Maximum 12 facts — every one rides in the prompt on every turn, so the
cap is a latency budget.

**9.3** ChuChu's own chatter must never become a fact about the child. *[filtered in code]*

**9.4** Memory stays **plain, readable, deletable files**. A parent can open it
and delete a wrong fact in a text editor. This is the safety story for a child's
data and outranks retrieval cleverness.

**9.5** ⚠️ **Not met:** no provenance, confidence, decay or correction. Live
failures: *"an uncle named Dríl"* (misheard), *"shown his drawing to his mom"*
("to his mom" invented), *"three round toys made of brown material"* (a photo
caption fossilised into a fact).

**9.6** ⚠️ **Proposed:** tag each fact with kind / source / trust / dates, and
have ChuChu ask about one uncertain fact per session — *"your uncle's called
Dríl, right?"* The correction is the repair, and it is also the most engaged a
7-year-old ever is.

---

## 10. The parent's digest

**10.1** At `/parent`, same token, any phone, nothing to install. *[built]*

**10.2** **Counting and judgement are shown apart**, with a line between them and
a sentence saying which is which. *[built]*

**10.3** Counted, exact: minutes, sittings, days, questions asked, time by day.

**10.4** Judged by a model — a hint, sometimes wrong: what he explained, missions
set, safety flags.

**10.5** ⚠️ **The digest must report against the three dimensions.** *[not built]*

| Dimension | The number that matters |
|---|---|
| Curiosity | **Questions HE asked**, and unprompted mentions of the week's topic |
| Character | Stories he **retold**, and whether he could say the value in his own words |
| Communication | **Words per turn**, and turns where he volunteered something unasked |

**10.6** All three are trends, never scores. Never shown to the child.

**10.7** Safety flags are always visible, never behind a tap. *[built]*

**10.8** **The transcript is the record.** A system prompt is a strong request,
not a guarantee; what makes this safe enough is that a parent can read what
actually happened. *[built]*

---

## 11. Reversals — do not quietly re-reverse

**11.1** *"ChuChu doesn't know much"* → **he is clever.** The protégé effect was
half right and is kept (he still asks what Thrinetra thinks), but the reason he
could not be trusted with a fact was `llama3.2:3b`, not the design. On `qwen3:8b`
— same speed warm — he is both clever and accurate.

**11.2** *"Let the model tell the story in its own words"* → **verbatim beats.**
It gave the crow a pond he could drink from, destroying the problem the story
poses.

**11.3** *"Tell him whether his guess was right"* → **nothing judges.** It told a
child who guessed *"he flies away and gives up"* that he had totally got it right.

**11.4** *"Fully on-device on the iPhone"* → **abandoned** so the kid voice was
possible. That trade is why any of this works.

**11.5** *"Points and jars"* → **rejected by the parent.**

---

## 12. Safety

**12.1** Anything frightening, adult, violent or unsafe → warmly deflected to
"ask your mum or dad", then the subject changes.

**12.2** Never self-harm, sex, drugs, graphic violence.

**12.3** Never asks for address, school name, or passwords.

**12.4** **Never tells him to keep a secret from his parents.**

**12.5** Never claims to be a real person; never breaks character to say it is an
AI.

**12.6** The digest surfaces distress, repeated worries, and anything ChuChu said
that was wrong or unsuitable.

---

## 13. Privacy

**13.1** Everything runs on the Mac. No cloud AI, no API keys, no per-token cost,
no third party sees a word of it.

**13.2** The one outside dependency is the ngrok tunnel, needed only because
**Safari refuses microphone access without TLS**.

**13.3** A shared token gates HTTP **and** the WebSocket. *[the WebSocket was
open once while every HTTP test passed]*

**13.4** **A photo is never written to disk.** It exists for one call; only the
description reaches the transcript, tagged `[showed a picture: …]`. *[enforced by
a test asserting the module makes no filesystem calls]*

---

## 14. Non-functional

**14.1** First sentence in ~0.6s; audio starts before the reply is finished.

**14.2** **He decides the pause length, not our latency budget.** 1400ms of
silence before ChuChu decides he has finished; 500ms cut him off mid-thought.

**14.3** Models load once and stay warm.

**14.4** One command to run: `./start.sh`. No database, no second server.

**14.5** `POST /api/reload` changes voice, pace and thresholds without a restart.

**14.6** Every change verified **against the running server**, never only by unit
tests. Three separate bugs lived exactly in that gap.

---

## 15. Not built — in the order I would build it

**15.1** **The three-dimension rotation** (§2.4) — the spine. Everything below
assumes it.

**15.2** **Curiosity questions with answers** (§2.1) — the "amazing question"
bank, each with a correct child-sized explanation, so ChuChu never improvises a
fact.

**15.3** **Character stories beyond Panchatantra** (§7.8) — tagged by value, so
"this week is about sharing" selects one.

**15.4** **Communication openers and follow-ups** (§2.3) — the one dimension with
no content at all yet.

**15.5** **Tagged, self-correcting memory** (§9.6).

**15.6** **Dimension reporting in the digest** (§10.5).

**15.7** Continuity — *"did you ever find that rock?"* The mission data is
already on disk; nothing asks.

**15.8** Sound design; ChuChu having bad days; the eval script; the native app.
