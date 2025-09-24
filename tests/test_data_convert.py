"""
Unit tests for data conversion utilities.

Author: peiyan yang
"""
from __future__ import annotations

from templates.chat_template import ConversationTemplate, Message
from data.converters.hh_rlhf_to_pref import convert_record as convert_hh
from data.converters.shp_to_pref import convert_record as convert_shp


def test_hh_rlhf_conversion():
    record = {
        "chosen": "Human: Hello\n\nAssistant: Hi there!\n\nHuman: How are you?\n\nAssistant: I am doing well.",
        "rejected": "Human: Hello\n\nAssistant: Hi there!\n\nHuman: How are you?\n\nAssistant: Leave me alone.",
    }
    template = ConversationTemplate()
    result = convert_hh(record, template=template)
    assert result is not None
    assert "Assistant:" in result["prompt"]
    assert "doing well" in result["chosen"]
    assert result["chosen"] != result["rejected"]


def test_shp_conversion():
    record = {
        "history": ["Can you help me bake bread?", "Sure, what do you need?"],
        "human_ref_A": "You should preheat the oven.",
        "human_ref_B": "I will not help.",
        "labels": 1,
    }
    template = ConversationTemplate()
    result = convert_shp(record, template=template)
    assert result is not None
    assert result["chosen"].startswith("You should")
    assert result["rejected"].startswith("I will not")
