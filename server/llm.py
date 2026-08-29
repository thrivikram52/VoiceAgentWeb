"""LLM client using Ollama via httpx (async)."""

import json
import re
from collections.abc import AsyncGenerator, Generator

import httpx

# Everything a sentence passes through on its way to the speaker goes through
# speakable(). Qwen3 emits emoji and occasional markdown; the TTS either mangles
# them or reads them aloud. Guarding here covers every caller, now and later.
_THINKING_RE = re.compile(r"<think>.*?</think>|</?think>", re.S)
_EMOJI_RE = re.compile(
    "[\U0001f000-\U0001faff\U00002600-\U000027bf\U0001f1e6-\U0001f1ff⬀-⯿️‍]"
)
_MARKDOWN_RE = re.compile(r"[*_`#>|~\[\]()]")


def strip_thinking(text: str) -> str:
    """Remove <think> blocks, including one left unclosed by a token limit."""
    return _THINKING_RE.sub(" ", text)


def speakable(text: str) -> str:
    """Reduce model output to something safe to hand a text-to-speech engine."""
    text = strip_thinking(text)
    text = _EMOJI_RE.sub("", text)
    text = _MARKDOWN_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    # One-shot prompts that ask for "the two sentences and nothing else" get them
    # back wrapped in quotes often enough to matter. Stripped here rather than at
    # each call site, because every prompt in this codebase is that shape.
    if len(text) > 1 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1].strip()
    return text


class LLMClient:
    """Manages conversation with an LLM via Ollama.

    Streams responses and yields complete sentences for TTS.
    """

    def __init__(
        self,
        model: str = "llama3.2:3b",
        base_url: str = "http://localhost:11434",
        system_prompt: str = "",
        max_turns: int = 10,
        max_sentences: int = 2,
        max_reply_tokens: int = 90,
    ):
        self.model = model
        self.base_url = base_url
        self.system_prompt = system_prompt
        self.max_turns = max_turns
        self.max_sentences = max_sentences
        self.max_reply_tokens = max_reply_tokens
        self._history: list[dict[str, str]] = []

    async def check_available(self) -> None:
        """Check if Ollama is running and the model is available."""
        async with httpx.AsyncClient() as client:
            try:
                resp = await client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
            except httpx.HTTPError as e:
                raise ConnectionError(
                    f"Cannot connect to Ollama at {self.base_url}. "
                    "Start it with: ollama serve"
                ) from e

            data = resp.json()
            model_names = [m["name"] for m in data.get("models", [])]
            if self.model not in model_names:
                raise ValueError(
                    f"Model '{self.model}' not found. "
                    f"Pull it with: ollama pull {self.model}\n"
                    f"Available: {model_names}"
                )

    async def chat(self, user_message: str) -> AsyncGenerator[str, None]:
        """Send a message and yield complete sentences.

        Args:
            user_message: The user's transcribed speech.

        Yields:
            Complete sentences as they become available.

        Note:
            History is NOT auto-saved by this generator. The caller must
            call save_assistant_response() with the collected sentences,
            even if interrupted, to keep conversation context consistent.
        """
        self._history.append({"role": "user", "content": user_message})
        self._trim_history()

        messages = [
            {"role": "system", "content": self.system_prompt},
            *self._history,
        ]

        buffer = ""
        # Hard cap on sentences. The prompt asks for one or two; a model that gets
        # excited about being a squirrel writes four. There is no barge-in on some
        # clients, so a long reply is unrecoverable — the child just waits.
        # Stopping here also stops the TTS work for sentences nobody will hear.
        spoken = 0

        async with httpx.AsyncClient(timeout=60.0) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                # think=false is load-bearing: on a hybrid-thinking model, reasoning
                # costs ~20x the latency (measured 6.13s vs 0.31s). Harmless on
                # models that don't think.
                json={
                    "model": self.model,
                    "messages": messages,
                    "stream": True,
                    "think": False,
                    "options": {"num_predict": self.max_reply_tokens},
                },
            ) as resp:
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    token = data.get("message", {}).get("content", "")
                    if not token:
                        continue

                    buffer += token
                    sentences, buffer = self._extract_sentences(buffer)
                    for sentence in sentences:
                        if text := speakable(sentence):
                            yield text
                            spoken += 1
                            if spoken >= self.max_sentences:
                                return          # closes the stream via the context manager

        # Whatever is left over, if we still have room for it
        if spoken < self.max_sentences and (text := speakable(buffer)):
            yield text

    async def complete(self, prompt: str, json_mode: bool = False) -> str:
        """One-shot completion with no history and no system prompt.

        json_mode constrains sampling to valid JSON at the Ollama level, which is
        worth far more than any amount of asking nicely in the prompt — a 3B model
        will otherwise wrap its object in prose and the parse fails.
        """
        payload = {
            "model": self.model,
            "stream": False,
            "think": False,
            "messages": [{"role": "user", "content": prompt}],
        }
        if json_mode:
            payload["format"] = "json"
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            return strip_thinking(resp.json()["message"]["content"]).strip()

    @property
    def history(self) -> list[dict[str, str]]:
        return list(self._history)

    def remember_turn(self, user_message: str, assistant_message: str) -> None:
        """Record a turn this client did not generate.

        Story mode speaks written-down lines rather than model output, but the
        conversation still has to make sense afterwards — both to the model on
        the next turn and to the memory pass at the end of the session.
        """
        self._history.append({"role": "user", "content": user_message})
        self._history.append({"role": "assistant", "content": assistant_message})
        self._trim_history()

    def save_assistant_response(self, text: str) -> None:
        """Save the assistant's response to history.

        Call this after chat() completes or is interrupted, passing the
        collected sentences. If text is empty, removes the dangling user message.
        """
        if text:
            self._history.append({"role": "assistant", "content": text})
        elif self._history and self._history[-1]["role"] == "user":
            self._history.pop()

    _SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")

    def _extract_sentences(self, buffer: str) -> tuple[list[str], str]:
        """Extract complete sentences from buffer.

        Returns:
            Tuple of (complete_sentences, remaining_buffer).
        """
        parts = self._SENTENCE_SPLIT_RE.split(buffer)
        if len(parts) > 1:
            sentences = [p.strip() for p in parts[:-1] if p.strip()]
            return sentences, parts[-1]
        return [], buffer

    def _chunk_sentences(
        self, tokens: list[str] | Generator[str, None, None]
    ) -> Generator[str, None, None]:
        """Sync version for testing: accumulate tokens, yield sentences."""
        buffer = ""
        for token in tokens:
            buffer += token
            sentences, buffer = self._extract_sentences(buffer)
            yield from sentences
        if buffer.strip():
            yield buffer.strip()

    def _trim_history(self) -> None:
        """Trim conversation history to max_turns."""
        max_messages = self.max_turns * 2
        if len(self._history) > max_messages:
            self._history = self._history[-max_messages:]

    def clear_history(self) -> None:
        """Clear conversation history."""
        self._history = []
