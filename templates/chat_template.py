"""
Provide a shared chat template abstraction across training stages.

Author: peiyan yang
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional

DEFAULT_SYSTEM_PROMPT = "You are a helpful, harmless, and honest assistant."
EOS_TOKEN = "</s>"


@dataclass
class Message:
    """Container for a single chat turn."""
    role: str
    content: str


class ConversationTemplate:
    """Render conversation messages into a plain-text prompt."""

    def __init__(
        self,
        default_system: str = DEFAULT_SYSTEM_PROMPT,
        assistant_prefix: str = "Assistant:",
        user_prefix: str = "User:",
        system_prefix: str = "System:",
        separator: str = "\n\n",
        eos_token: str = EOS_TOKEN,
    ) -> None:
        self.default_system = default_system
        self.assistant_prefix = assistant_prefix
        self.user_prefix = user_prefix
        self.system_prefix = system_prefix
        self.separator = separator
        self.eos_token = eos_token

    def render(
        self,
        messages: Iterable[Message],
        add_generation_prompt: bool = True,
        system_prompt: Optional[str] = None,
    ) -> str:
        lines: List[str] = []
        sys_prompt = system_prompt or self.default_system
        if sys_prompt:
            lines.append(f"{self.system_prefix} {sys_prompt.strip()}")
        for message in messages:
            if message.role == "user":
                lines.append(f"{self.user_prefix} {message.content.strip()}")
            elif message.role == "assistant":
                lines.append(f"{self.assistant_prefix} {message.content.strip()}")
            elif message.role == "system":
                lines.append(f"{self.system_prefix} {message.content.strip()}")
            else:
                lines.append(f"{message.role.capitalize()}: {message.content.strip()}")
        if add_generation_prompt:
            lines.append(f"{self.assistant_prefix}")
        rendered = self.separator.join(lines).strip()
        if add_generation_prompt and not rendered.endswith(self.separator):
            rendered = f"{rendered}{self.separator}"
        return rendered

    def apply_chat_template(
        self,
        messages: Iterable[Message],
        add_generation_prompt: bool = False,
        system_prompt: Optional[str] = None,
    ) -> str:
        text = self.render(messages, add_generation_prompt=add_generation_prompt, system_prompt=system_prompt)
        return f"{text}{self.eos_token}" if add_generation_prompt else text

    @property
    def eos_token(self) -> str:
        return self._eos_token

    @eos_token.setter
    def eos_token(self, value: str) -> None:
        self._eos_token = value or EOS_TOKEN
