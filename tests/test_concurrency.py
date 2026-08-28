"""Two people talking at once must not kill the server.

This is not hypothetical. A second client connected while the first was mid-turn
and whisper.cpp aborted the whole process:

    GGML_ASSERT(!sched->is_alloc) failed

Not an exception — an abort, taking every session down, not just the two that
collided. On a family Mac two clients is a phone and a laptop, or a phone that
reconnected before the old socket closed.
"""

import threading

import numpy as np
import pytest

from server.stt import SpeechToText
from server.tts import TextToSpeech


class TestSharedModelsAreSerialised:
    def test_stt_holds_a_lock_while_transcribing(self, monkeypatch):
        stt = SpeechToText.__new__(SpeechToText)
        stt._lock = threading.Lock()
        overlaps = []

        class Model:
            def transcribe(self, audio):
                # If the lock is doing its job, no other thread is inside here.
                overlaps.append(stt._lock.locked())
                return []

        stt._model = Model()
        threads = [threading.Thread(target=stt.transcribe, args=(np.zeros(160),))
                   for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(overlaps) == 8
        assert all(overlaps), "transcribe ran without holding the lock"

    def test_streaming_tts_holds_the_lock_for_the_whole_generation(self):
        """Per-chunk locking would not help: the model is stateful while
        streaming, so two interleaved callers corrupt both streams."""
        tts = TextToSpeech.__new__(TextToSpeech)
        tts._lock = threading.Lock()
        tts._engine = "qwen3"
        tts._speed = 1.0
        tts._qwen3_language = "English"
        tts._qwen3_instruct = "x"
        tts.sample_rate = 24000
        seen = []

        class Chunk:
            audio = np.zeros(8, dtype=np.float32)

        class Model:
            def generate_voice_design(self, **kwargs):
                for _ in range(3):
                    seen.append(tts._lock.locked())
                    yield Chunk()

        tts._qwen3_model = Model()
        list(tts.synthesize_streaming("hello"))

        assert seen == [True, True, True]


@pytest.mark.parametrize("cls", [SpeechToText, TextToSpeech])
def test_the_lock_survives_a_refactor(cls):
    """Named directly so nobody removes it as an unused attribute."""
    assert "_lock" in cls.__init__.__code__.co_names
