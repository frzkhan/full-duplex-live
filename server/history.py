"""Conversation history with truncate-to-spoken for interrupted assistant turns."""

from __future__ import annotations

from dataclasses import dataclass, field

SYSTEM_PROMPT = """You are a friendly, helpful voice assistant on a live call.

Speak like a person on the phone: short sentences, no lists, no markdown, no emojis. Keep most answers to two to four sentences unless the user asks for more detail."""

INTERRUPTION_NOTE = """You were just interrupted mid-answer. The user heard only this much of your last reply (it is already in the history, truncated): see the last assistant message.
The part they did NOT hear was:
\"\"\"{remainder}\"\"\"

Respond to what the user just said. Do not repeat or apologise for the interruption, and do not open with an acknowledgment such as "sure" or "okay" because one has already been played. If their interruption did not change the topic, after answering them briefly resume the unheard part in a sentence or two (e.g. "...as I was saying, ..."). If the topic changed, drop the unheard part."""


@dataclass
class History:
    messages: list[dict] = field(default_factory=list)
    pending_remainder: str | None = None

    def add_user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def add_assistant(self, text: str) -> None:
        self.messages.append({"role": "assistant", "content": text})

    def record_interrupted_assistant(self, full_text: str, spoken_chars: int) -> str:
        """Store only what was actually spoken. Returns the spoken prefix."""
        spoken = full_text[:spoken_chars].rstrip()
        remainder = full_text[spoken_chars:].strip()
        content = (spoken + "—") if spoken else "—"
        self.messages.append({"role": "assistant", "content": content})
        self.pending_remainder = remainder or None
        return spoken

    def build(self) -> list[dict]:
        """Messages for the LLM. The interruption note is consumed once."""
        system = SYSTEM_PROMPT
        if self.pending_remainder is not None:
            system += "\n\n" + INTERRUPTION_NOTE.format(remainder=self.pending_remainder)
        return [{"role": "system", "content": system}, *self.messages]

    def consume_interruption(self) -> None:
        self.pending_remainder = None
