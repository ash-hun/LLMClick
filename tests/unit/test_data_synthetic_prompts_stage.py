"""`data_synthetic` data/prompts_stage.py: the attachment line a request's state carries."""

from data.prompts_stage import attachment_line

KINDS = ["spreadsheet", "pdf"]


def test_attachments_become_one_line_of_kinds_and_sizes() -> None:
    attachments = [{"type": "spreadsheet", "tokens": 4200}, {"type": "pdf", "tokens": 900.0}]
    assert attachment_line(attachments, KINDS) == "Attachments: spreadsheet (4200 tokens), pdf (900 tokens)"


def test_entries_of_another_kind_or_without_a_size_are_dropped() -> None:
    attachments = [{"type": "video", "tokens": 10}, {"type": "pdf", "tokens": 0}, {"type": "pdf", "tokens": True}, "pdf", {"type": "pdf"}]
    assert attachment_line(attachments, KINDS) == "" and attachment_line([], KINDS) == ""
    assert attachment_line([*attachments, {"type": "pdf", "tokens": 3}], KINDS) == "Attachments: pdf (3 tokens)"
