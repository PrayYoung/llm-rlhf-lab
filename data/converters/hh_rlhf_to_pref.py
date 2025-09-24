"""
Convert Anthropic HH-RLHF samples into the unified preference schema.

Author: peiyan yang
"""
from __future__ import annotations

from typing import Dict, List, Optional

from templates.chat_template import ConversationTemplate, Message

DEFAULT_SYSTEM = "You are a helpful, harmless, and honest assistant."


def _parse_transcript(transcript: str) -> List[Message]:
    messages: List[Message] = []
    for block in transcript.strip().split("\n\n"):
        block = block.strip()
        if not block:
            continue
        lower = block.lower()
        if lower.startswith("human:"):
            content = block.split(":", 1)[1].strip()
            messages.append(Message(role="user", content=content))
        elif lower.startswith("assistant:"):
            content = block.split(":", 1)[1].strip()
            messages.append(Message(role="assistant", content=content))
        else:
            # Fallback: alternate roles by order, assume first is user.
            role = "user" if len(messages) % 2 == 0 else "assistant"
            messages.append(Message(role=role, content=block))
    return messages


def convert_record(
    record: Dict[str, str],
    template: Optional[ConversationTemplate] = None,
    system_prompt: Optional[str] = None,
) -> Optional[Dict[str, str]]:
    transcript_chosen = record.get("chosen")
    transcript_rejected = record.get("rejected")
    if not transcript_chosen or not transcript_rejected:
        return None

    messages_chosen = _parse_transcript(transcript_chosen)
    messages_rejected = _parse_transcript(transcript_rejected)
    if not messages_chosen or not messages_rejected:
        return None

    # Ensure both transcripts share the same dialogue prefix.
    prefix_messages: List[Message] = []
    for m_chosen, m_rejected in zip(messages_chosen, messages_rejected):
        if m_chosen.role != m_rejected.role or m_chosen.role == "assistant":
            break
        if m_chosen.content != m_rejected.content:
            break
        prefix_messages.append(Message(role=m_chosen.role, content=m_chosen.content))

    # The last assistant message is the completion.
    chosen_completion = next((m.content for m in reversed(messages_chosen) if m.role == "assistant"), None)
    rejected_completion = next((m.content for m in reversed(messages_rejected) if m.role == "assistant"), None)
    if chosen_completion is None or rejected_completion is None:
        return None

    if template is None:
        template = ConversationTemplate(default_system=system_prompt or DEFAULT_SYSTEM)

    prompt_text = template.render(prefix_messages, add_generation_prompt=True)
    return {
        "prompt": prompt_text,
        "chosen": chosen_completion.strip() + template.eos_token,
        "rejected": rejected_completion.strip() + template.eos_token,
    }
