"""Session manager — orchestrates the VAD->STT->LLM->TTS pipeline per WebSocket connection."""

import asyncio
import enum
import logging
import queue as thread_queue
import random
import re
import time

import numpy as np
from fastapi import WebSocket

from server import (breaks, curiosity, dimensions, facts, memory, praise,
                    prompts, story, topic, vision)
from server.config import Config
from server.llm import LLMClient, speakable
from server.stt import SpeechToText
from server.tts import TextToSpeech
from server.vad import VoiceActivityDetector

logger = logging.getLogger(__name__)

#: What was used last, so the next session cannot repeat it. Process-wide rather
#: than per-session because each connection builds a fresh SessionManager — the
#: repetition a child notices is between visits, not within one.
_last_used: dict[str, str] = {}


def _pick(options: list[str], slot: str) -> str:
    """A different one from last time. Random alone repeats often enough to be
    noticed, and being told the same anecdote twice running is exactly what
    makes a character feel like a machine."""
    choice = random.choice([o for o in options if o != _last_used.get(slot)])
    _last_used[slot] = choice
    return choice


# Silence gap appended between TTS sentences (in samples at TTS sample rate)
_SENTENCE_GAP_MS = 250

#: A reconnect this soon after his last turn is the same conversation carrying
#: on, not a new one. Long enough to cover a dropped socket and a re-tap; short
#: enough that coming back after tea gets a proper hello.
_SAME_CONVERSATION_S = 120

# Minimum audio duration (seconds) to process after bot was recently speaking.
# Filters out short interrupt words ("wait", "stop") that sneak through.
_MIN_POST_SPEAK_AUDIO_SECS = 1.5


class SessionState(enum.Enum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"


class SessionManager:
    """Manages one voice conversation session (one per WebSocket connection).

    Coordinates the pipeline: incoming audio -> VAD -> STT -> LLM -> TTS -> outgoing audio.
    Handles barge-in via both server-side VAD and client-side interrupt signals.
    """

    def __init__(
        self,
        ws: WebSocket,
        vad: VoiceActivityDetector,
        stt: SpeechToText,
        llm: LLMClient,
        tts: TextToSpeech,
        config: Config,
        kid,
    ):
        self.ws = ws
        self.vad = vad
        self.stt = stt
        self.llm = llm
        self.tts = tts
        self.config = config
        self.kid = kid
        self.state = SessionState.IDLE
        self._pipeline_task: asyncio.Task | None = None
        self._interrupt_event = asyncio.Event()
        self._interrupt_count = 0
        self._post_interrupt_cooldown = 0.0
        self._last_speak_end = 0.0  # when bot last stopped speaking
        self._audio_sent_this_turn = False
        self._story: story.Story | None = None
        self._story_offered = False
        #: (key, value) picked when a story was offered, waiting for his yes.
        self._story_on_offer: tuple[str | None, str] | None = None
        #: The dimension's content has not been brought out yet this session.
        self._drive_pending = True
        self._answered_a_question = False
        self._digressions = 0
        self._dwelled = False
        self._dimension: str | None = None
        #: (question, true answer) he has been asked but not yet told.
        self._wondering: tuple[str, str] | None = None
        #: what ChuChu last asked about his day, for the follow-up.
        self._asked_about: str | None = None

        # Carry what we learned about him into this session's system prompt.
        facts = memory.load_facts(kid)
        if facts:
            self.llm.system_prompt += memory.facts_prompt(facts)
            logger.info(f"loaded {len(facts)} remembered facts")

        # …and what the parent asked ChuChu to be curious about this week.
        week = topic.current(kid)
        if week:
            self.llm.system_prompt += topic.prompt_block(kid)
            topic.note_episode(kid)
            logger.info(f"weekly topic: {week['title']} (day {week['day']})")

    async def finish(self) -> None:
        """Called when the connection closes: distil this session into memory.json."""
        facts = await memory.remember(self.llm, self.kid, self.llm.history)
        logger.info(f"session ended, {len(facts)} facts remembered")

    async def _send_state(self, state: SessionState) -> None:
        self.state = state
        await self.ws.send_json({"type": "state", "state": state.value})

    async def _send_transcript(self, role: str, text: str, final: bool = True) -> None:
        # Every finalised line of the conversation, both sides, lands on disk here.
        # Interim (final=False) updates are partial re-sends of the same reply.
        if final:
            memory.log_turn(self.kid, role, text)
        await self.ws.send_json({
            "type": "transcript", "role": role, "text": text, "final": final,
        })

    async def _send_interrupt(self) -> None:
        await self.ws.send_json({"type": "interrupt"})

    #: ChuChu opening rather than waiting to be spoken to. He has a life between
    #: visits — the character prompt is full of it — so opening with what he has
    #: been up to is in character, and it hands Thrinetra something to react to
    #: instead of a silent screen to think of something for.
    #: The adventure is PICKED HERE, not offered to the model as a menu. Given a
    #: list of examples llama3.2:3b chose the flowerpot eight times in one day —
    #: a small model asked to be spontaneous returns the most salient option
    #: every single time. Variety has to be chosen by something that can count.
    _ADVENTURES = [
        "you raced another squirrel along the top of a wall and won",
        "you fell asleep in a flowerpot and woke up covered in soil",
        "a crow stole a biscuit right out of your paws",
        "you found a seed shaped like a tiny heart and hid it",
        "you got stuck upside down on a window grill for ages",
        "it rained and you sheltered under one enormous leaf",
        "you watched a line of ants carrying a whole chilli",
        "you tried to jump to a branch, missed, and landed in a bush",
        "a cat looked at you for a very long time and you both froze",
        "you found a puddle with the whole sky in it",
        "you spent the morning trying to open a very stubborn nut",
        "a butterfly landed on your nose and you sneezed",
    ]

    #: The session's objective, and it comes from the PARENT's list — the week's
    #: topic they picked, never something the app invented. The opening question
    #: is the objective: it is how the topic gets raised without a lesson.
    #:
    #: The question itself is written down in topic.py. Asked to invent one,
    #: qwen3:8b produced a closed quiz question with a shaky fact in it, then
    #: repeated it four sessions running. ChuChu only delivers it — and may
    #: warm it up with something he remembers, which is what makes it his.
    async def start(self) -> None:
        await self._send_state(SessionState.LISTENING)

    def _spawn(self, coro) -> None:
        """Run a speaking turn as the cancellable pipeline task.

        Everything that speaks MUST go through here. Awaited inline instead, it
        blocks the WebSocket receive loop, so the server cannot even hear the
        interrupt — measured: cutting in during the opening line left ChuChu
        talking for another ten seconds, because nothing was reading the socket.
        Only _run_pipeline had ever been a task, which is why ordinary replies
        were interruptible and these two were not.
        """
        if self._pipeline_task and not self._pipeline_task.done():
            self._pipeline_task.cancel()
        self._interrupt_event.clear()
        self._pipeline_task = asyncio.create_task(coro)

    def open_talk(self) -> None:
        """ChuChu speaks first. Returns immediately; he talks in the background."""
        self._spawn(self._open_talk())

    async def _open_talk(self) -> None:
        """Failures are swallowed: an opening line is a nicety, and a session
        that will not start because the greeting broke is not."""
        try:
            # He was talking seconds ago — this is the same conversation with a
            # dropped socket in the middle of it, not a new visit. Opening again
            # here is how one afternoon collected four different openings, each
            # starting a fresh subject over the top of what he was in the middle
            # of asking. Say nothing and listen.
            if breaks.since_last_turn(self.kid) < _SAME_CONVERSATION_S:
                logger.info(f"{self.kid.slug} reconnected mid-talk — not reopening")
                return

            # FIRST OBJECTIVE: TALK TO HIM. Every session opens as a
            # conversation — hello, something of ChuChu's own, a question about
            # him. The dimension no longer chooses the opening; it chooses what
            # ChuChu DRIVES with later, if the talk runs dry (parent, 2026-09-05:
            # "first objective, talk to him; if no topics, drive with short
            # stories"). A session where he arrives full of things to say may
            # never see its dimension at all, and that is a good session.
            self._dimension = dimensions.next_one(self.kid)
            week = topic.current(self.kid)
            facts = memory.load_facts(self.kid)
            knows = (f"Things you know about him, which you may weave in ONLY if "
                     f"one connects naturally: {'; '.join(facts[-4:])}.\n\n"
                     if facts else "")
            logger.info(f"dimension (drives when dry): {self._dimension}")

            lines = await self._open_with_his_day(knows)
            lines = [line for line in lines if line]

            await self._send_state(SessionState.SPEAKING)
            self._audio_sent_this_turn = False
            first = True
            for line in lines:
                await self._send_transcript(
                    "assistant", " ".join(lines), final=(line is lines[-1])
                )
                await self._speak(line, first)
                first = False
            # The opener makes the conversation live. Without this, a re-tap
            # seconds later read as a NEW conversation — he collected a second
            # opening (once, a story) on top of the first.
            breaks.touch(self.kid)
        except asyncio.CancelledError:
            logger.info("opening line interrupted")
        except Exception as e:
            logger.error(f"opening line failed: {e}")
        finally:
            self._last_speak_end = time.monotonic()
            await self._send_state(SessionState.LISTENING)

    async def _open_with_a_wonder(self, week) -> list[str]:
        """CURIOSITY. He is asked, and deliberately NOT told — the answer waits
        for his guess. A guess made before the answer arrives is the whole
        difference between listening and thinking."""
        question, answer = curiosity.pick(self.kid, week["key"] if week else None)
        curiosity.note_asked(self.kid, question)
        self._wondering = (question, answer)
        logger.info(f"wondering: {question[:60]}")
        return [speakable(await self.llm.complete(
            curiosity.ask_prompt(self.kid, question)))]

    #: His turn has no topic in it: a few words, or an explicit nothing. Not a
    #: question (that is a topic) and not a greeting (that deserves a hello
    #: back, not a story landing on it — the original complaint).
    _NO_TOPIC = re.compile(
        r"\b(nothing|nothing much|dunno|don'?t know|no idea|bored|boring|"
        r"i don'?t have)\b", re.I)

    def _dry(self, said: str) -> bool:
        if story.is_question(said) or story.is_greeting(said):
            return False
        return len(said.split()) <= 3 or bool(self._NO_TOPIC.search(said))

    async def _drive(self) -> list[str]:
        """The talk has run dry, so ChuChu brings something — ONCE a session.

        The session's dimension picks what: Character offers a story, Curiosity
        asks a wonder, Communication (whose opener already ran) offers a story
        too — "if no topics, drive with short stories" is the parent's spec.
        An offer, never a launch: the story still waits for his yes."""
        self._drive_pending = False
        week = topic.current(self.kid)
        # One story a day is the meal; a second is a screen. told_today() had
        # no caller at all — the rule existed and nothing enforced it.
        if (self._dimension == dimensions.CURIOSITY
                or story.told_today(self.kid)):
            return await self._open_with_a_wonder(week)
        return self._offer_a_story()

    def _offer_a_story(self) -> list[str]:
        """The story is OFFERED, never launched.

        The opener used to speak beat 1 straight off the WebSocket. He walked
        in, said "hai", and the hello was swallowed as beat one's answer — the
        story stepped forward and he was talked over inside two turns
        (2026-09-05). _story_turn already says it: starting one is his call,
        never ours. Invention waits for his yes too."""
        value = story._pick(story.VALUES, "value")
        key = story.pick_by_value(self.kid, value)
        self._story_on_offer = (key, value)
        self._story_offered = True
        hook = (story.CATALOGUE[key]["title"] if key
                else "a brand-new one nobody has ever heard")
        logger.info(f"offering {key or 'an invented story'} for: {value}")
        return [story.offer(self.kid, hook)]

    async def _story_from_offer(self, week) -> "story.Story":
        """The story he just said yes to — offered, invented, or freshly picked.

        The written classics FIRST. Eighteen stories told to children for two
        thousand years beat anything invented this afternoon, and the measured
        gap was not close. Invention only when a value's stories are used up,
        and it fails closed to a written one."""
        key, value = self._story_on_offer or (None, None)
        self._story_on_offer = None
        if key:
            return story.Story(self.kid, key)
        if value:
            data = await story.invent(self.llm, self.kid, value)
            if data:
                logger.info(f"library exhausted for '{value}', invented '{data['title']}'")
                return story.Story(self.kid, "invented", data)
        fallback = story.pick(self.kid, week["key"] if week else None)
        return story.Story(self.kid, fallback)

    async def _open_with_his_day(self, knows: str) -> list[str]:
        """How every session opens. No teaching at all. A WRITTEN greeting with
        his name first — the prompt said "say hello" and the model skipped it —
        then ChuChu goes first with something of his own so it is a conversation
        and not an interview, then asks about his day and stays on whatever he
        answers."""
        opener = _pick(dimensions.TALK_OPENERS, "opener")
        self._asked_about = opener
        hello = _pick(dimensions.GREETINGS, "greeting").format(child=self.kid.name)
        return [hello, speakable(await self.llm.complete(prompts.get(
            "communication/open", **self.kid.vars(),
            adventure=_pick(self._ADVENTURES, "adventure"),
            opener=opener, knows=knows,
        )))]

    def handle_image(self, image: bytes) -> None:
        """He held something up to the camera. Runs in the background so he can
        interrupt it — see _spawn."""
        if self.state != SessionState.LISTENING:
            return
        self._spawn(self._look(image))

    async def _look(self, image: bytes) -> None:
        """Look at the picture and react.

        A separate path from a spoken turn, because it is a separate model and a
        much slower one. ChuChu says "let me look" immediately — several seconds
        of silence after a child shows you his drawing reads as being ignored,
        and that is the one thing this feature must never do.

        The JPEG is never written to disk. Only the description reaches the
        transcript, tagged so a parent reading it knows a picture was involved.
        """
        self._audio_sent_this_turn = False
        await self._send_state(SessionState.SPEAKING)
        try:
            await self._speak("Ooh! Let me look!", is_first=True)

            description = await vision.describe(
                image, self.config.vision_model, self.config.ollama_base_url,
                age=self.kid.age,
            )
            if not description:
                await self._speak("Oh no, my eyes went all blurry. Show me again?",
                                  is_first=False)
                return

            logger.info(f"vision: {description[:90]}")
            # Logged as HIS turn, because showing you something is his turn. The
            # tag keeps it honest — a parent should never mistake a machine's
            # reading of a photo for something the child actually said.
            await self._send_transcript("user", f"[showed a picture: {description}]")

            reaction = speakable(await self.llm.complete(
                vision.reaction_prompt(self.kid, description)
            ))
            if not reaction:
                return
            await self._send_transcript("assistant", reaction)
            await self._speak(reaction, is_first=False)
            self.llm.remember_turn(f"(showed you: {description})", reaction)
            # Bringing something to show is an interaction, and a good one.
            await self.ws.send_json({"type": "praise"})
        except asyncio.CancelledError:
            logger.info("picture turn interrupted")
        except Exception as e:
            logger.error(f"image turn failed: {e}")
        finally:
            self._last_speak_end = time.monotonic()
            await self._send_state(SessionState.LISTENING)

    async def handle_interrupt_from_client(self) -> None:
        """Handle interrupt signal sent by the browser (client-side detection)."""
        if self.state != SessionState.SPEAKING:
            return

        logger.info("Client-side interrupt received")
        await self._do_interrupt()

    async def _do_interrupt(self) -> None:
        """Execute interrupt: cancel pipeline, reset state, notify client."""
        self._interrupt_event.set()
        if self._pipeline_task and not self._pipeline_task.done():
            self._pipeline_task.cancel()
        self._interrupt_count = 0
        self.vad.reset()
        self._post_interrupt_cooldown = time.monotonic() + (
            self.config.interrupt_cooldown_ms / 1000
        )
        await self._send_interrupt()
        await self._send_state(SessionState.LISTENING)

    async def handle_audio(self, audio_bytes: bytes) -> None:
        """Process incoming audio chunk from the browser."""
        if time.monotonic() < self._post_interrupt_cooldown:
            return

        chunk = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        if len(chunk) < self.config.chunk_size:
            chunk = np.pad(chunk, (0, self.config.chunk_size - len(chunk)))
        elif len(chunk) > self.config.chunk_size:
            for i in range(0, len(chunk), self.config.chunk_size):
                segment = chunk[i : i + self.config.chunk_size]
                if len(segment) == self.config.chunk_size:
                    await self._process_vad_chunk(segment)
            return

        await self._process_vad_chunk(chunk)

    async def _process_vad_chunk(self, chunk: np.ndarray) -> None:
        """Process a single VAD-sized chunk."""
        if self.state == SessionState.SPEAKING:
            # Only arm barge-in once we have actually sent audio this turn.
            #
            # SPEAKING is set before the LLM runs, but the first audio byte leaves
            # 2-3s later. In that gap the client is not playing, so it is NOT
            # suppressing its mic — it streams room noise straight at us, and we
            # cancelled the reply before it was ever spoken. Any background sound
            # meant ChuChu never finished a sentence.
            if not self._audio_sent_this_turn:
                self._interrupt_count = 0
                return

            # Server-side barge-in detection (backup — client-side is primary)
            is_speech = self.vad.is_speech(
                chunk, threshold=self.config.interrupt_vad_threshold
            )
            if is_speech:
                self._interrupt_count += 1
            else:
                self._interrupt_count = 0

            if self._interrupt_count >= self.config.interrupt_consecutive_chunks:
                logger.info("Server-side barge-in detected")
                await self._do_interrupt()
            return

        if self.state != SessionState.LISTENING:
            return

        # Normal VAD processing
        audio_segment = self.vad.process_chunk(chunk)
        if audio_segment is not None:
            audio_duration = len(audio_segment) / self.config.sample_rate

            # Filter out short utterances right after bot was speaking
            # (likely interrupt words that leaked through cooldown)
            time_since_speak = time.monotonic() - self._last_speak_end
            if time_since_speak < 3.0 and audio_duration < _MIN_POST_SPEAK_AUDIO_SECS:
                logger.info(
                    f"Discarding short utterance ({audio_duration:.1f}s) "
                    f"shortly after bot spoke ({time_since_speak:.1f}s ago)"
                )
                return

            self._interrupt_event.clear()
            self._pipeline_task = asyncio.create_task(
                self._run_pipeline(audio_segment)
            )

    async def _send_audio(self, payload: bytes) -> None:
        """Every outgoing audio byte goes through here so barge-in knows we
        have genuinely started speaking (see _process_vad_chunk)."""
        self._audio_sent_this_turn = True
        await self.ws.send_bytes(payload)

    async def _stream_tts(self, sentence: str, is_first: bool) -> None:
        """Stream TTS audio chunks to the client as they're generated."""
        q: thread_queue.Queue[tuple[np.ndarray, int] | None] = thread_queue.Queue()

        def _produce():
            for chunk in self.tts.synthesize_streaming(sentence):
                q.put(chunk)
            q.put(None)

        loop = asyncio.get_event_loop()
        producer = loop.run_in_executor(None, _produce)

        first_chunk = True
        sr = self.tts.sample_rate
        while True:
            chunk = await asyncio.to_thread(q.get)
            if chunk is None:
                break
            if self._interrupt_event.is_set():
                break

            audio_data, sr = chunk

            # Add silence gap before first chunk of non-first sentences
            if first_chunk and not is_first:
                gap_samples = int(sr * _SENTENCE_GAP_MS / 1000)
                silence = np.zeros(gap_samples, dtype=np.int16)
                audio_data = np.concatenate([silence, audio_data])

            await self._send_audio(audio_data.tobytes())
            first_chunk = False

        await producer

    async def _story_turn(self, said: str) -> list[str] | None:
        """This turn's sentences if a story is running, else None.

        Starting one is his call, never ours — a story he did not ask for is a
        lesson with a squirrel on it.

        Two pieces, in order: an answer to whatever he just interrupted with
        (generated, because it has to be), then the next line of the story
        (written down, because it must not drift). Both, every turn — that is
        what makes a digression harmless rather than something to recover from.
        """
        # "Hai" is him at the door, not an answer. It gets a hello back (free
        # chat), and everything pending stays exactly where it was: an open
        # offer stays open, a running story holds its breath, and no beat
        # steps forward. His hello was being consumed as beat one's answer.
        if story.is_greeting(said):
            return None

        just_started = False
        # He asked for one, or he said yes to the one ChuChu just offered. The
        # offer only counts for the very next thing he says: "yes" three turns
        # later is agreeing with something else entirely.
        offered = self._story_offered
        self._story_offered = False
        if self._story is None and (story.wants_story(said)
                                    or (offered and story.is_yes(said))):
            week = topic.current(self.kid)
            self._story = await self._story_from_offer(week)
            just_started = True
            logger.info(f"story: {self._story.title}")

        if self._story is None:
            return None

        # A digression paused the story last turn. HIS subject keeps the floor
        # for this whole turn — answering him and then resuming in the same
        # breath is what an adult with an agenda does, and he can tell. The
        # story comes back on the turn after, with a spoken bridge, or right
        # now if he asks for it.
        if self._digressions:
            if not self._dwelled and not self._WANTS_IT_BACK.search(said):
                self._dwelled = True
                return None            # free chat stays on whatever he raised
            coming_back = story.bridge()
        else:
            coming_back = None

        # Did he just answer the question the last beat asked him? Worked out
        # before stepping, because after it last_line is the NEXT thing.
        self._answered_a_question = praise.answered(said, self._story.last_line)

        said_back = []
        # Two turns need no separate reply: the one where he asked for a story
        # (the story is the reply), and any turn where he is retelling (the next
        # thing he hears must be about what he just remembered, not a reply to it).
        if (story.deserves_reply(said)
                and not just_started
                and not self._story.expects_retell):
            reply = speakable(await self.llm.complete(
                story.answer_prompt(self.kid, said, self._story.last_line,
                                    self._story.coming_next)
            ))
            if reply:
                said_back.append(reply)

        self._digressions = 0          # he is playing along again
        self._dwelled = False
        if coming_back:
            said_back.append(coming_back)
        said_back.append(self._story.step(said))
        if not self._story.active:
            self._story = None          # finished; the next ask starts a new one
        return said_back

    #: Short enough to be a reaction to what ChuChu just said ("did he?", "why?",
    #: "then what?"). Longer than this and he has brought his own subject.
    _REACTION_WORDS = 4

    #: Steering that is not a question. He said "I'm asking about Lord Ganesha
    #: friends. Don't talk about the story." — as plain an instruction as a
    #: 7-year-old can give, with no question mark in it, and it was ignored
    #: because the check only looked for questions. A child telling you to stop
    #: is the strongest signal in the whole system.
    _STEERING = re.compile(
        r"\b(don'?t|do not|stop|no more|not that|i'?m asking|i am asking|"
        r"listen|i want to know|i said|answer me|tell me about|forget the story|"
        r"not the story|another one)\b",
        re.I,
    )

    #: Him calling the paused story back himself, which skips the dwell turn.
    _WANTS_IT_BACK = re.compile(
        r"\b(story|then what|what happen|what next|go on|carry on|continue|"
        r"tell me more|keep going)\b",
        re.I,
    )

    def _asked_something_else(self, said: str) -> bool:
        """Has he put his own question, rather than played along?

        A story beat ends with a question, so a short "did he?" is him engaging
        and the story should carry on. "Can you tell me Lord Ganesha's friends?"
        is not that, and it must not be answered with pebbles. Nor is "Don't talk
        about the story" — an instruction with no question mark in it, which the
        first version of this check sailed straight past.

        Pausing rather than abandoning: one digression and the story waits. Two
        in a row and it is let go entirely — he has moved on, and a story he has
        to fight past is worse than no story.
        """
        steering = bool(self._STEERING.search(said))
        asking = story.is_question(said) and len(said.split()) >= self._REACTION_WORDS
        if not (steering or asking):
            return False

        self._wondering = None
        self._asked_about = None
        if self._story is not None:
            self._digressions += 1
            if self._digressions >= 2:
                logger.info(f"{self.kid.slug} has moved on — letting the story go")
                self._story = None
            else:
                logger.info(f"{self.kid.slug} asked something else — story waits")
        return True

    async def _answer_from_facts(self, said: str) -> list[str] | None:
        """His question, answered from something checked — or None to let the
        conversation handle it normally."""
        fact = facts.lookup(said)
        if not fact:
            return None
        reply = speakable(await self.llm.complete(prompts.get(
            "facts/answer", said=said, fact=fact, **self.kid.vars()
        )))
        return [reply] if reply else None

    async def _dimension_turn(self, said: str) -> list[str] | None:
        """The second half of Curiosity and of Communication, or None.

        Both are one turn deep on purpose. After this the conversation is just a
        conversation — the dimension chose how it started, and a child who wanted
        to talk about his dog by turn three should be talking about his dog.
        """
        # HIS SUBJECT WINS. Thrinetra said ChuChu "was saying something else" —
        # he answered a wonder with something of his own and got the answer to a
        # question he had moved on from. A dimension chooses how the talk STARTS;
        # it is not a script the child has to stay inside. If he asks something,
        # that is him steering, and the pending objective is dropped rather than
        # queued: nothing here is worth more than replying to what he just said.
        # A hello is answered with a hello. The wonder he is owed and the
        # question he was asked both stay pending — "hai" was about to be
        # handed to the tell prompt as his GUESS at the wonder.
        if story.is_greeting(said):
            return None

        if story.is_question(said):
            if self._wondering or self._asked_about:
                logger.info(f"{self.kid.slug} changed the subject — following")
            self._wondering = None
            self._asked_about = None
            return None

        if self._wondering:
            question, answer = self._wondering
            self._wondering = None          # he is owed the answer exactly once
            reply = speakable(await self.llm.complete(
                curiosity.tell_prompt(self.kid, question, answer, said)
            ))
            return [reply] if reply else None

        if self._asked_about:
            asked = self._asked_about
            self._asked_about = None
            reply = speakable(await self.llm.complete(
                prompts.get("communication/follow", asked=asked, said=said, **self.kid.vars())
            ))
            return [reply] if reply else None

        return None

    async def _speak(self, text: str, is_first: bool) -> None:
        """One sentence out to the client, whichever engine is loaded.

        Single path on purpose: the reply and the goodbye both come through here,
        so the sentence gap, the interrupt check and the streaming/non-streaming
        branch cannot drift apart between them.
        """
        if self.tts.supports_streaming:
            await self._stream_tts(text, is_first)
            return

        result = await asyncio.to_thread(self.tts.synthesize, text)
        if result is None or self._interrupt_event.is_set():
            return
        audio_data, sr = result
        if not is_first:
            gap = np.zeros(int(sr * _SENTENCE_GAP_MS / 1000), dtype=np.int16)
            audio_data = np.concatenate([gap, audio_data])
        await self._send_audio(audio_data.tobytes())

    async def _run_pipeline(self, audio: np.ndarray) -> None:
        """Run STT -> LLM -> TTS pipeline for a complete audio segment."""
        full_response: list[str] = []
        stt_ms = 0
        llm_ms = 0
        tts_ms = 0
        try:
            # --- STT ---
            await self._send_state(SessionState.THINKING)

            t0 = time.monotonic()
            result = await asyncio.to_thread(self.stt.transcribe, audio)
            stt_ms = round((time.monotonic() - t0) * 1000)
            if result is None:
                await self._send_state(SessionState.LISTENING)
                return

            logger.info(f"STT: {result.text} ({stt_ms}ms)")
            await self._send_transcript("user", result.text)

            # --- LLM -> TTS streaming ---
            self._audio_sent_this_turn = False
            await self._send_state(SessionState.SPEAKING)

            is_first_sentence = True

            # HIS QUESTION COMES FIRST. ALWAYS. Before the story, before the
            # dimension, before anything ChuChu had planned to say.
            #
            # This check used to live inside _dimension_turn, which is never
            # reached while a story is running — so a story swallowed every
            # question put to it. Thrinetra asked six times who Lord Ganesha's
            # friends were and was answered six times with a crow and a pot:
            #
            #     HIM   : Can you tell me Lord Ganesha's friends?
            #     CHUCHU: Ooh, good guess, let us see! So he looked around, and
            #             he saw little pebbles lying on the ground.
            #     HIM   : I'm asking about Lord Ganesha friends.
            #     CHUCHU: I'm asking about Lord Ganesha friends too! He dropped
            #             them in the pot, one by one by one!
            #
            # A friend who does that is not listening, and a child works that out
            # faster than we do. Nothing in this app outranks answering him.
            if self._asked_something_else(result.text):
                # If we have a CHECKED answer to what he asked, use it. The model
                # is fluent about Hindu mythology and wrong about its details —
                # asked three times who Ganesha's friends are it said Brahma and
                # Vishnu, then "a mouse friend named Murugan", then snake, monkey
                # and elephant. A wrong name told to a child is worse than none.
                told = await self._answer_from_facts(result.text)
            else:
                told = await self._story_turn(result.text)
                if not told:
                    told = await self._dimension_turn(result.text)
                # He has nothing — no topic, no story running, nothing owed.
                # Now, and only now, ChuChu drives with the session's dimension.
                if (not told and self._drive_pending and self._story is None
                        and self._dry(result.text)):
                    told = await self._drive()
            for line in told or []:
                if self._interrupt_event.is_set():
                    break
                full_response.append(line)
                await self._send_transcript(
                    "assistant", " ".join(full_response), final=False
                )
                await self._speak(line, is_first_sentence)
                is_first_sentence = False
            if told:
                # Keep the conversation coherent for memory and for whatever he
                # says next, even though chat() never ran this turn.
                self.llm.remember_turn(result.text, " ".join(told))

            # Ten minutes in, ChuChu winds it up himself and sends him outside.
            # Checked before the reply, spoken after it: answering what he just
            # said and *then* leaving is a friend going home. Cutting him off
            # mid-sentence to announce a break is the thing we are replacing.
            time_to_go = breaks.tick(self.kid, self.config)["nudge"]

            # Skipped during a story: ChuChu has already said his piece above, and
            # a second free-form reply on top would talk over the story he is in
            # the middle of telling.
            if not told:
                async for sentence in self.llm.chat(result.text):
                    if self._interrupt_event.is_set():
                        break

                    if is_first_sentence:
                        llm_ms = round((time.monotonic() - t0) * 1000) - stt_ms

                    full_response.append(sentence)
                    await self._send_transcript(
                        "assistant", " ".join(full_response), final=False
                    )

                    # TTS for this sentence
                    t_tts = time.monotonic()
                    await self._speak(sentence, is_first_sentence)
                    if is_first_sentence:
                        tts_ms = round((time.monotonic() - t_tts) * 1000)
                    is_first_sentence = False

            if time_to_go and not self._interrupt_event.is_set():
                week = topic.current(self.kid)
                goodbye = speakable(
                    await breaks.farewell(self.llm, self.kid,
                                          week["title"] if week else None)
                )
                if goodbye:
                    full_response.append(goodbye)
                    await self._send_transcript(
                        "assistant", " ".join(full_response), final=False
                    )
                    await self._speak(goodbye, is_first_sentence)
                    is_first_sentence = False

            # Save response to history. During a story the turn is already in
            # history via remember_turn(), so saving again would duplicate it.
            if full_response and not told:
                self.llm.save_assistant_response(" ".join(full_response))

            if not self._interrupt_event.is_set():
                if full_response:
                    reply = " ".join(full_response)
                    await self._send_transcript("assistant", reply, final=True)
                    # Sent after the reply is complete, so the hearts land while
                    # ChuChu is still saying the delighted thing rather than
                    # before he has said anything at all.
                    if (praise.earned(result.text, reply)
                            or self._answered_a_question):
                        await self.ws.send_json({"type": "praise"})
                    await self.ws.send_json({
                        "type": "timing",
                        "stt_ms": stt_ms,
                        "llm_ms": llm_ms,
                        "tts_ms": tts_ms,
                    })
                self._last_speak_end = time.monotonic()
                await self._send_state(SessionState.LISTENING)

        except asyncio.CancelledError:
            logger.info("Pipeline cancelled (barge-in)")
            if full_response:
                self.llm.save_assistant_response(" ".join(full_response))
            self._last_speak_end = time.monotonic()
        except Exception as e:
            logger.error(f"Pipeline error: {e}")
            await self.ws.send_json({"type": "error", "message": str(e)})
            self._last_speak_end = time.monotonic()
            await self._send_state(SessionState.LISTENING)
