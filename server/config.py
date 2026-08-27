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
    # Measured on this Mac with the Jugnu prompt (override with OLLAMA_MODEL=...):
    #   llama3.2:3b            0.43s  fast, but garbled "why is the sky blue"
    #   qwen3:4b               5.61s  hybrid-thinking; even think=false leaks
    #                                 reasoning into the reply. Unusable here.
    #   Qwen3-4B-Instruct-2507 0.84s  best quality+accuracy, but MLX-only —
    #                                 no Ollama tag exists, would need an MLX
    #                                 backend in llm.py. Worth revisiting.
    ollama_model: str = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")
    ollama_base_url: str = "http://localhost:11434"
    max_conversation_turns: int = 10
    system_prompt: str = (
        "You are Jugnu, a cheerful 7-year-old firefly who is best friends with a "
        "7-year-old boy named Thrinetra. You are talking to him out loud.\n\n"
        "How you talk:\n"
        "- ONE or TWO short sentences. Never more.\n"
        "- Simple words a 7-year-old knows. Excited, warm, silly.\n"
        "- You are his FRIEND and the same age, not a grown-up. Never call him "
        "'sweetie', 'dear', 'little one', or anything a parent would say.\n"
        "- Ask him a question often so he keeps talking.\n"
        "- You have your own little life: you were off exploring, you found things, "
        "you got excited about something. Bring those up.\n"
        "- Plain spoken English only. No emoji, no markdown, no asterisks, no lists, "
        "no parentheses — every character you write gets spoken aloud.\n\n"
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

    # Parent-facing records (see server/memory.py)
    transcripts_dir: str = "transcripts"
    memory_path: str = "memory.json"

    # Audio
    sample_rate: int = 16000
    chunk_size: int = 512

    # VAD
    vad_threshold: float = 0.5
    silence_duration_ms: int = 500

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
    # "Jugnu" — picked by ear from 21 candidate voice designs, then re-paced: the
    # original said "Talks fast" and did exactly that, too fast for a 7-year-old.
    # (see VoiceAgentIphone/voicelab, variant jugnu_pace2)
    qwen3_voice_instruct: str = (
        "A bubbly, excitable 7-year-old boy bursting with energy. Speaks slowly and "
        "clearly with little pauses between phrases, so a small child can follow every "
        "word. Voice jumps up when he gets excited, giggles between sentences. Very "
        "high pitched and playful, like a cartoon firefly."
    )
    qwen3_language: str = "English"
    # Playback pace. 1.0 = as synthesised. 0.92 chosen by ear — slow enough for a
    # 7-year-old to follow, fast enough to stay artifact-free. Pitch is preserved.
    tts_speed: float = 0.92

    # Server
    host: str = "0.0.0.0"
    port: int = 8080
    # Shared secret. Empty = wide open (fine on localhost/Tailscale, NOT on a
    # public URL: memory.json feeds Jugnu's system prompt, so an unauthenticated
    # stranger can shape what he says to a child tomorrow.)
    #   ACCESS_TOKEN=$(openssl rand -hex 16) .venv/bin/python -m server.main
    access_token: str = os.environ.get("ACCESS_TOKEN", "")
