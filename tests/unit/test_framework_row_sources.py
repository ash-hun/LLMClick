"""`framework` modeling/tuning/row_sources.py: rows held out of a source, and the file naming them as part of the identity."""

import json
from pathlib import Path

import pytest

from modeling.tuning.row_sources import local_jsonl
from modeling.modeling_config import Keyed, keyed_identity, local_paths


def written(path: Path, rows: list[dict[str, object]]) -> str:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return str(path)


def test_excluded_rows_are_left_out_before_the_limit(tmp_path: Path) -> None:
    rows = written(tmp_path / "rows.jsonl", [{"state": "a", "n": 1}, {"state": "b", "n": 2}, {"state": "c", "n": 3}])
    held_out = written(tmp_path / "held_out.jsonl", [{"state": "a", "id": "x"}, {"state": "elsewhere"}])
    assert [row["n"] for row in local_jsonl({"path": rows})] == [1, 2, 3]
    assert [row["n"] for row in local_jsonl({"path": rows, "exclude": held_out, "limit": 1})] == [2]


def test_rows_without_a_state_cannot_be_excluded(tmp_path: Path) -> None:
    rows = written(tmp_path / "rows.jsonl", [{"text": "a"}])
    with pytest.raises(KeyError, match="state"):
        local_jsonl({"path": rows, "exclude": written(tmp_path / "held_out.jsonl", [{"state": "a"}])})


def test_the_excluded_file_is_part_of_the_identity(tmp_path: Path) -> None:
    rows, held_out = written(tmp_path / "rows.jsonl", [{"state": "a"}]), written(tmp_path / "held_out.jsonl", [{"state": "a"}])
    entry = Keyed(name="local_jsonl", **{"path": rows, "exclude": held_out})
    before = keyed_identity([entry])
    assert local_paths([entry]) == [rows, held_out] and len(keyed_identity([Keyed(name="local_jsonl", **{"path": rows})])[0]) == 2
    written(tmp_path / "held_out.jsonl", [{"state": "b"}])
    assert keyed_identity([entry]) != before
