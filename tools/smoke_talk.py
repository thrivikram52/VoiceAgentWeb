"""End-to-end smoke test against a RUNNING server: speak a sentence, get audio back.

    say -o /tmp/q.aiff "Hi ChuChu, what did you do today?"
    ffmpeg -y -i /tmp/q.aiff -ar 16000 -ac 1 /tmp/q.wav
    .venv/bin/python tools/smoke_talk.py /tmp/q.wav

Unit tests cannot catch what this catches. The barge-in bug only appears when
real audio arrives while the server is mid-turn, and the auth bug only appeared
against the actual process. Anything that ships to a child gets tested here.
"""

import asyncio
import json
import pathlib
import sys
import wave

import websockets

from server.config import Config

config = Config()
URL = "ws://localhost:8080/ws?k=" + pathlib.Path(".jugnu-token").read_text().strip()
FRAME = 512  # samples @ 16 kHz, matching the browser client


async def main(wav_path: str) -> int:
    with wave.open(wav_path, "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1, "need 16kHz mono"
        pcm = w.readframes(w.getnframes())

    audio_bytes = 0
    replies: list[str] = []
    cancelled = False

    async with websockets.connect(URL, max_size=None) as ws:
        await ws.send(json.dumps({"type": "config", "sampleRate": 16000}))

        async def feed():
            # Let ChuChu finish his written greeting first — sending straight
            # away barges in on it, and the run reports "interrupted" for what
            # is actually correct barge-in behaviour.
            await asyncio.sleep(6)
            step = FRAME * 2  # int16
            for i in range(0, len(pcm), step):
                await ws.send(pcm[i : i + step])
                await asyncio.sleep(0.032)          # real-time pacing
            # Trailing silence so the server's VAD sees end-of-speech. Derived
            # from the config, never hardcoded: this was 40 frames (1.28s) and
            # raising silence_duration_ms to 1400ms made the test fail with "no
            # audio" — which reads exactly like a broken TTS.
            tail = int((config.silence_duration_ms / 1000) * 16000 / FRAME) + 20
            for _ in range(tail):
                await ws.send(b"\x00" * step)
                await asyncio.sleep(0.032)

        feeder = asyncio.create_task(feed())
        try:
            while True:
                msg = await asyncio.wait_for(ws.recv(), timeout=25)
                if isinstance(msg, bytes):
                    audio_bytes += len(msg)
                    continue
                data = json.loads(msg)
                if data.get("type") == "transcript" and data.get("final"):
                    who = "him " if data["role"] == "user" else "jugnu"
                    print(f"  {who}: {data['text']}")
                    if data["role"] != "user":
                        replies.append(data["text"])
                elif data.get("type") == "interrupt":
                    cancelled = True
                    print("  !! interrupted")
                elif data.get("type") == "timing":
                    print(f"  timing: {data}")
                    break
        except asyncio.TimeoutError:
            print("  (timed out waiting for a reply)")
        finally:
            feeder.cancel()

    secs = audio_bytes / 2 / 24000
    print(f"\naudio received: {audio_bytes} bytes (~{secs:.1f}s)")
    ok = bool(replies) and audio_bytes > 0 and not cancelled
    print("RESULT:", "PASS" if ok else "FAIL"
          + ("  (reply was interrupted)" if cancelled else "")
          + ("  (no audio)" if not audio_bytes else ""))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1])))
