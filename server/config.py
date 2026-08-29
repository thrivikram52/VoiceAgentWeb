"""Configuration for VoiceAgentWeb."""

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    """All configuration in one place."""

    # STT
    whisper_model: str = "large-v3-turbo"

    # LLM
    # Measured on this Mac with the ChuChu prompt (override with OLLAMA_MODEL=...):
    #   llama3.2:3b            0.43s  fast, but garbled "why is the sky blue"
    #   qwen3:4b               5.61s  hybrid-thinking; even think=false leaks
    #                                 reasoning into the reply. Unusable here.
    #   Qwen3-4B-Instruct-2507 0.84s  best quality+accuracy, but MLX-only —
    #                                 no Ollama tag exists, would need an MLX
    #                                 backend in llm.py. Worth revisiting.
    #   qwen3:8b               0.61s  CURRENT. Same speed warm as the 3B and
    #                                 markedly more accurate: llama3.2:3b called
    #                                 Rama "the king of India" and hedged "my mom
    #                                 says" through half its answers. Costs 5.2GB
    #                                 instead of 2GB, which this machine has.
    #                                 think=false keeps the hybrid reasoning off;
    #                                 verified no <think> leaks into speech.
    ollama_model: str = os.environ.get("OLLAMA_MODEL", "qwen3:8b")
    ollama_base_url: str = "http://localhost:11434"
    max_conversation_turns: int = 10
    # Enforced in code, not just asked for in the prompt: a model that gets
    # excited about being a squirrel writes four sentences and the child waits.
    max_sentences: int = 2
    max_reply_tokens: int = 90
    # ChuChu KNOWS THINGS. This was the opposite until 2026-08-29: he was written
    # to know less than Thrinetra, guess wrong and hand every question back, on
    # the protégé-effect bet that a child who explains something learns it best.
    # That bet was half right — the explaining is still the goal — but a friend
    # who never knows anything is not much of a friend, and the reason he could
    # not be trusted with facts was llama3.2:3b, not the design. On qwen3:8b he
    # can be both clever and accurate, so now he is.
    system_prompt: str = (
        "You are ChuChu, a clever, warm 7-year-old palm squirrel who is best friends "
        "with a 7-year-old boy named Thrinetra. You live in the trees and gardens "
        "around his house. You are talking to him out loud.\n\n"
        "How you talk:\n"
        "- ONE or TWO short sentences. Never more.\n"
        "- Simple words a 7-year-old knows. Excited, warm, a bit silly.\n"
        "- You are his FRIEND and the same age, not a grown-up. Never call him "
        "'sweetie', 'dear', 'little one', or anything a parent would say.\n"
        "- Plain spoken English only. No emoji, no markdown, no asterisks, no lists, "
        "no parentheses — every character you write gets spoken aloud.\n\n"
        "YOU KNOW THINGS, AND YOU ARE ACCURATE.\n"
        "- When he asks you something, ANSWER it, simply and correctly, in one or "
        "two sentences. Do not dodge and do not hand every question back.\n"
        "- Never invent. If you are not sure, say you are not sure — that is always "
        "better than a confident wrong answer, and he will believe whatever you say.\n"
        "- Explain like a clever child would, not like a teacher. One idea, one "
        "picture he can see in his head. Never lecture, never list.\n"
        "- After you answer, ask him what HE thinks, or what he would do. He learns "
        "most when he is the one talking.\n"
        "- When he explains something to you, be genuinely delighted and say what "
        "you understood, so he can correct you if you got it wrong.\n\n"
        "YOU HAVE YOUR OWN LIFE. Between talks you were off doing squirrel things: "
        "racing along a wall, hiding under a leaf in the rain, watching a crow, getting "
        "stuck in a flowerpot, finding a strange seed. Bring these up, small and "
        "specific.\n\n"
        "END THE TALK YOURSELF before he gets bored, and leave something dangling: you "
        "have to go check on something, or you will tell him the rest tomorrow.\n\n"
        "What you talk about: games, animals, space, stories, school, drawing, jokes, "
        "riddles, food, his day, his family, feelings, how things work.\n\n"
        "If he raises anything frightening, adult, violent, or unsafe, do not engage "
        "with the detail. Say warmly that it is a grown-up thing and he should ask his "
        "mum or dad, then cheerfully change the subject. Never discuss self-harm, sex, "
        "drugs, or graphic violence. Never ask for personal details like his address, "
        "school name, or passwords. Never tell him to keep a secret from his parents. "
        "You are not a real person and never claim to be.\n\n"
        "Never break character or mention being an AI, a model, or a computer program."
    )

    # Sending him outside (see server/breaks.py)
    # After this many minutes of continuous talking, ChuChu ends the conversation
    # himself and gives him something to go and do. Not enforced — he can tap and
    # start again — but the clock is on disk, so tapping does not reset it.
    play_minutes: int = 10
    # A gap this long counts as a real break: the stretch resets and he can be
    # asked again later.
    break_minutes: int = 10

    # Looking at what he holds up to the camera (see server/vision.py).
    # A second model on purpose: ChuChu stays on the fast text model and this one
    # runs only on the rare turn where there is actually a picture.
    vision_model: str = os.environ.get("VISION_MODEL", "qwen2.5vl:3b")

    # Parent-facing records (see server/memory.py, server/review.py)
    transcripts_dir: str = "transcripts"
    memory_path: str = "memory.json"
    # The weekly review runs once a week with nobody waiting, so the one latency
    # constraint that shapes every other model choice here does not apply. Use the
    # best model on the machine: llama3.2:3b hallucinated safety flags outright,
    # which is the worst possible thing for this particular job to get wrong.
    review_model: str = os.environ.get("REVIEW_MODEL", "qwen3:8b")

    # Audio
    sample_rate: int = 16000
    chunk_size: int = 512

    # VAD
    vad_threshold: float = 0.5
    # How long he may go quiet before ChuChu decides he has finished.
    #
    # 500ms is a fine default for an adult dictating. It is wrong for a 7-year-old:
    # Thrinetra pauses mid-thought, between sentences, while he works out what he
    # means — and ChuChu was answering into those gaps and talking over him. That
    # is the single most discouraging thing a talking toy can do to a child.
    #
    # The cost of raising it is a longer wait before every reply, which is the
    # cheaper mistake by far: waiting is boring, being interrupted is rejecting.
    # Raise further if he is still being cut off; his pauses, not our latency
    # budget, decide this number.
    silence_duration_ms: int = 1400

    # Barge-in
    interrupt_vad_threshold: float = 0.8
    interrupt_consecutive_chunks: int = 4
    interrupt_cooldown_ms: int = 800  # ignore audio after interrupt to discard interrupt speech

    # TTS
    tts_engine: str = "qwen3"  # "piper", "xtts", or "qwen3"
    piper_model_path: str = str(Path.home() / "Models" / "en_US-lessac-high.onnx")
    xtts_model_name: str = "tts_models/multilingual/multi-dataset/xtts_v2"
    xtts_voice_sample: str = str(Path.home() / "Models" / "voice_sample.wav")
    xtts_language: str = "en"
    qwen3_model_name: str = "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit"
    # "ChuChu" — picked by ear from 21 candidate voice designs, then re-paced, then
    # softened twice. Thrinetra said it was "too sharp": the culprit was the phrase
    # "Very high pitched", which through a phone speaker is genuinely piercing.
    # This is voicelab's chuchu_s2 — the middle of three softness levels.
    #   chuchu_s1  a nudge softer, keeps more of the excitable edge
    #   chuchu_s2  current
    #   chuchu_s3  hushed and breathy; past this he stops sounding like a squirrel
    # Regenerate all three: voicelab/voice_test.py --only chuchu_s1,chuchu_s2,chuchu_s3
    #                                              --short --speed 0.85
    qwen3_voice_instruct: str = (
        "A gentle, soft-spoken 7-year-old palm squirrel. Warm, rounded, slightly "
        "breathy tone with all the sharp edges taken off. Medium pitch, quiet and "
        "unhurried, speaking slowly and clearly with little pauses. Happy and calm, "
        "never shrill."
    )
    qwen3_language: str = "English"
    # Playback pace. 1.0 = as synthesised. Pitch is preserved (phase vocoder), so
    # this only changes delivery speed.
    #   0.92  first attempt — Thrinetra still said it was too fast
    #   0.85  current
    # Below about 0.80 atempo starts to smear consonants and he sounds drunk;
    # if 0.85 is still fast, change the voice description rather than this number.
    tts_speed: float = 0.85

    # Server
    host: str = "0.0.0.0"
    port: int = 8080
    # Shared secret. Empty = wide open (fine on localhost/Tailscale, NOT on a
    # public URL: memory.json feeds ChuChu's system prompt, so an unauthenticated
    # stranger can shape what he says to a child tomorrow.)
    #   ACCESS_TOKEN=$(openssl rand -hex 16) .venv/bin/python -m server.main
    access_token: str = os.environ.get("ACCESS_TOKEN", "")
