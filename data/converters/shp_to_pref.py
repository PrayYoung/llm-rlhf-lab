"""
Convert Stanford SHP records into the unified preference schema.

Author: peiyan yang
"""
from __future__ import annotations

from typing import Dict, List, Optional

from templates.chat_template import ConversationTemplate, Message

DEFAULT_SYSTEM = "You are a helpful, harmless, and honest assistant."


def _history_to_messages(history: List[str]) -> List[Message]:
    messages: List[Message] = []
    role = "user"
    for snippet in history:
        text = snippet.strip()
        if not text:
            continue
        messages.append(Message(role=role, content=text))
        role = "assistant" if role == "user" else "user"
    return messages


def convert_record(
    record: Dict[str, object],
    template: Optional[ConversationTemplate] = None,
    system_prompt: Optional[str] = None,
) -> Optional[Dict[str, str]]:
    history = record.get("history") or []
    messages = _history_to_messages(list(history))

    response_a = str(record.get("human_ref_A", "")).strip()
    response_b = str(record.get("human_ref_B", "")).strip()
    if not response_a or not response_b:
        return None

    label = record.get("labels", 0)
    if isinstance(label, list):
        label = label[0]
    label = int(label)

    if template is None:
        template = ConversationTemplate(default_system=system_prompt or DEFAULT_SYSTEM)

    prompt_text = template.render(messages, add_generation_prompt=True)
    if label == 1:
        chosen, rejected = response_a, response_b
    else:
        chosen, rejected = response_b, response_a
    return {
        "prompt": prompt_text,
        "chosen": chosen + template.eos_token,
        "rejected": rejected + template.eos_token,
    }
