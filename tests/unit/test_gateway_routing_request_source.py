"""`gateway_routing` data/request_source.py: hand-labelled requests become the decision rows of a data config."""

import json
from pathlib import Path

import pytest

from data.request_source import decision_requests, synthetic_settings

CONFIG = "configs/data/gateway_routing_claude.yaml"


def test_requests_take_the_questions_criteria_and_attachment_line_of_the_config() -> None:
    settings = synthetic_settings(CONFIG)
    rows = decision_requests({"path": "samples/gateway_routing_requests.jsonl", "config": CONFIG})
    assert [row["id"] for row in rows] == ["example-1", "example-2", "example-3", "example-4"]
    first = rows[0]
    assert first["state"].startswith("Attachments: spreadsheet (4200 tokens)\n--- spreadsheet ---\n지점,2분기")
    assert "\n\n첨부한 3분기" in first["state"]
    assert first["questions"]["task"]["criteria"] == settings.select.decision.criteria and first["questions"]["task"]["label"] == "data_analysis"
    assert first["questions"]["complexity"]["criteria"] == settings.select.scored.criteria and first["questions"]["complexity"]["label"] == "medium"
    assert rows[1]["state"] == "아래 문장을 영어로 번역해 줘: 회의는 내일 오전 열 시로 옮겼습니다."
    assert rows[2]["state"].startswith("Attachments: pdf (9800 tokens), pdf (7600 tokens), pdf (11200 tokens)\n\n")
    assert len(decision_requests({"path": "samples/gateway_routing_requests.jsonl", "config": CONFIG, "limit": 2})) == 2


def test_a_row_with_an_unknown_label_or_the_wrong_config_is_refused(tmp_path: Path) -> None:
    rows = tmp_path / "rows.jsonl"
    rows.write_text(json.dumps({"instruction": "x", "task": "poetry", "complexity": "low"}) + "\n")
    with pytest.raises(ValueError, match="row 0 of .*poetry"):
        decision_requests({"path": str(rows), "config": CONFIG})
    rows.write_text(json.dumps({"instruction": "x", "task": "other"}) + "\n")
    with pytest.raises(ValueError, match="row 0 of .*complexity"):
        decision_requests({"path": str(rows), "config": CONFIG})
    with pytest.raises(ValueError, match="not a data_synthetic config"):
        synthetic_settings("configs/data/synthetic.yaml")
