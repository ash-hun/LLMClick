"""`data_synthetic` data/prompts_stage.py: the attachment line a request carries, and what steers the requests."""

import json
from typing import Any

from data.prompts_stage import attachment_block, attachment_line, labelled_requests

KINDS = ["spreadsheet", "pdf"]


def test_attachments_become_one_line_of_kinds_and_sizes() -> None:
    attachments = [{"type": "spreadsheet", "tokens": 4200}, {"type": "pdf", "tokens": 900.0}]
    assert attachment_line(attachments, KINDS) == "Attachments: spreadsheet (4200 tokens), pdf (900 tokens)"


def test_entries_of_another_kind_or_without_a_size_are_dropped() -> None:
    attachments = [{"type": "video", "tokens": 10}, {"type": "pdf", "tokens": 0}, {"type": "pdf", "tokens": True}, "pdf", {"type": "pdf"}]
    assert attachment_line(attachments, KINDS) == "" and attachment_line([], KINDS) == ""
    assert attachment_line([*attachments, {"type": "pdf", "tokens": 3}], KINDS) == "Attachments: pdf (3 tokens)"


def asked(seed_id: str, calls: int, params: dict[str, Any]) -> list[str]:
    prompts: list[str] = []

    def ask(messages: list[dict[str, str]]) -> str:
        prompts.append(messages[0]["content"])
        return json.dumps([{"history": [], "request": "a request"}])

    seed = {"id": seed_id, "kind": "coding", "text": "a situation"}
    for index in range(calls):
        labelled_requests(None, seed, index, {"labels": {"coding": "writes code"}, **params}, ask)
    return prompts


def test_topics_and_levels_turn_by_call_and_a_seed_starts_at_its_own_topic() -> None:
    params = {"topics": ["sales", "law", "travel", "health"], "levels": ["easy", "hard"]}
    prompts = asked("a", 4, params)
    assert all(sum(f"field: {topic}." in prompt for prompt in prompts) == 1 for topic in params["topics"])
    assert ["they are easy." in prompt for prompt in prompts] == [True, False, True, False]
    assert asked("a", 4, params) == prompts and asked("b", 1, params)[0] != prompts[0]


def test_without_topics_and_levels_nothing_is_added_to_the_prompt() -> None:
    assert asked("a", 1, {}) == asked("b", 1, {}) and "field:" not in asked("a", 1, {})[0]


def test_the_block_carries_how_each_file_begins_and_the_whole_size() -> None:
    attachments = [{"type": "spreadsheet", "tokens": 4200, "content": " a,b\n1,2345 "}, {"type": "pdf", "tokens": 90}, {"type": "video", "tokens": 5, "content": "x"}]
    assert attachment_block(attachments, KINDS, 5) == "Attachments: spreadsheet (4200 tokens), pdf (90 tokens)\n--- spreadsheet ---\na,b\n1"
    assert attachment_block(attachments, KINDS, 0) == attachment_line(attachments, KINDS) and attachment_block([], KINDS, 5) == ""


def test_the_teacher_is_asked_for_file_text_only_with_attachment_chars() -> None:
    with_text, without = (asked("a", 1, {"attachments": KINDS, **more})[0] for more in ({"attachment_chars": 40}, {}))
    assert "up to 40 characters" in with_text and '"content": "..."' in with_text and "content" not in without
