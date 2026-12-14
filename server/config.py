"""Configuration for VoiceAgentWeb."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from server import prompts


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
    max_sentences: int = 3
    max_reply_tokens: int = 130
    # ChuChu's character brief. It lives in prompts/character/system.md with
    # every other prompt — it is the longest and most-edited text in the project,
    # and it had no business being a fourteen-line implicit concatenation inside
    # a dataclass. Read at construction so /api/reload picks up an edit.
    #
    # It says YOU KNOW THINGS, AND YOU ARE ACCURATE. That is a reversal: he was
    # written to know LESS than Thrinetra until the model got good enough to be
    # both clever and correct. See docs/requirements.md §11.1.
    system_prompt: str = field(
        default_factory=lambda: prompts.raw("character/system")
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
