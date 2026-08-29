# CURIO — handoff

*Updated 2026-08-29. Read `requirements.md` then `architecture.md` first; this
file is only where things stand and what to do next.*

## Where we are

Working end to end. A 7-year-old opens a home-screen app on an iPhone, talks to a
palm squirrel called ChuChu, shows him drawings, hears stories and gets asked
things — all running on one Mac, nothing leaving the house.

Branch **`jugnu-kids-bot`** in `VoiceAgentWeb`. `main` untouched. **164 tests.**

```sh
cd ~/Workspace/HobbyProjects/VoiceAgentWeb && ./start.sh
```

Phone: `https://overdrawn-province-emu.ngrok-free.dev/?k=<.jugnu-token>`
Digest: the same URL plus `/parent`

## Done

| | |
|---|---|
| The three C's | `dimensions.py`. Every session opens on Curiosity, Character or Communication, never the same twice running |
| Curiosity | 100 questions, ten per topic, each with its true answer. Ask → guess → tell |
| Character | 18 written stories covering 10 values; invention as backstop behind two gates |
| Communication | 16 openers about his day, then follow-ups that stay on what he said |
| Voice | Picked by ear from 21 candidates, re-paced and softened twice on his own feedback |
| Character brief | Clever and accurate: answers properly, then asks what HE thinks |
| Seeing | He shows a drawing; `qwen2.5vl:3b` looks in 0.8s. The photo never touches disk |
| Interrupting | He can cut in during anything. 3–7ms |
| Breaks | ChuChu ends it himself after 10 minutes and leaves an errand |
| Memory | 12 facts, and the parent can **edit and delete them** from the digest |
| Digest | `/parent`. Counting and judgement shown apart. Topic picker |
| Prompts | All 14 in `prompts/` as plain text, hot-reloadable |
| Kid UI | The squirrel is the whole interface. Nothing to read |

## Next, in order

1. **Reference-audio voice cloning.** The voice re-generates per sentence and the
   drift is audible — Thrinetra's father heard it before we did.
   `architecture.md` §10. The most noticeable open defect.
2. **Tagged, self-correcting memory.** kind / source / trust / dates, expiry for
   `moment` facts, and ChuChu asking about one uncertain fact per session so the
   child is the one who corrects it.
3. **Dimension reporting in the digest.** Three numbers instead of one: questions
   HE asked, stories retold, words per turn.
4. **Continuity.** He was set a mission yesterday; nothing asks about it today,
   though the data is on disk.
5. **A goal per session, checked at the end.** Right now a brilliant session and
   a "hi" are indistinguishable to the system.
6. Sound design · ChuChu having bad days · the eval script · the native app.

## Things that will bite you

- **Verify at the destination, not the source.** Four separate bugs lived in that
  gap: auth that passed every test while `/ws` was open; middleware registered
  after a blocking call; CSS cached on the phone; a page that rendered perfectly
  and ignored every tap. `curl` the running server and drive the real button.
- **A screenshot is not a functional test.** See bug 9 in `architecture.md`.
- **`ACCESS_TOKEN` must be set** or the auth gate silently turns off.
- **ngrok domain and authtoken must be the same account**, and a fast restart
  404s the tunnel for a few seconds.
- **Every memory fact rides in the prompt on every turn.** Read `memory.json`
  occasionally — or now, just open `/parent`.
- **A prompt's own example comes back as its answer.** Four times. Describe the
  bar; never write a quotable example.
- **The wire protocol is implemented twice** — `frontend/js/websocket.js` and
  `Jugnu/Sources/VoiceClient.swift`. Nothing catches drift but runtime.
- **The authtoken in the git history should be rotated.**

## Open questions only Thrinetra can answer

1. Does the 1400ms pause window feel laggy now that he is not being talked over?
2. Do the invented stories read as thinner to him than the written ones?
3. Which of the three C's does he actually come back for?
4. Does he ever bring the week's topic up first? That is the headline number on
   the digest and the only cheap evidence that any of this teaches.
5. Does ChuChu need to keep talking with the screen off? Decides PWA vs native.
