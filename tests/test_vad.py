"""Tests for VAD module."""

import numpy as np
import pytest

from server.vad import VoiceActivityDetector, VADState


class TestChildPauseWindow:
    """Thrinetra pauses mid-thought and ChuChu answered into the gap, talking over
    him. The window is the fix, and it is only correct if the chunk arithmetic is
    right — silence_duration_ms is meaningless on its own."""

    def test_config_allows_a_childs_pause(self):
        from server.config import Config

        # 500ms suits an adult dictating. A 7-year-old needs about a second.
        assert Config().silence_duration_ms >= 1200

    def test_the_window_is_the_milliseconds_it_claims(self):
        vad = VoiceActivityDetector(silence_duration_ms=1400,
                                    sample_rate=16000, chunk_size=512)
        actual_ms = vad._silence_chunks_threshold * 512 / 16000 * 1000
        assert 1300 <= actual_ms <= 1400


class TestVADState:
    def test_initial_state_is_idle(self):
        vad = VoiceActivityDetector()
        assert vad.state == VADState.IDLE

    def test_reset_clears_state(self):
        vad = VoiceActivityDetector()
        vad._audio_buffer.append(np.zeros(512, dtype=np.float32))
        vad._silence_chunks = 5
        vad.state = VADState.SPEAKING
        vad.reset()
        assert vad.state == VADState.IDLE
        assert vad._audio_buffer == []
        assert vad._silence_chunks == 0


class TestVADProcessChunk:
    def test_silence_returns_none(self):
        vad = VoiceActivityDetector()
        silence = np.zeros(512, dtype=np.float32)
        result = vad.process_chunk(silence)
        assert result is None
        assert vad.state == VADState.IDLE

    def test_is_speech_returns_bool(self):
        vad = VoiceActivityDetector()
        silence = np.zeros(512, dtype=np.float32)
        result = vad.is_speech(silence)
        assert isinstance(result, bool)
