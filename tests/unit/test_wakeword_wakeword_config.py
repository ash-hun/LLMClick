"""`wakeword` modeling/wakeword/wakeword_config.py: aliases change the identity only when set."""

from pathlib import Path

import pytest

from modeling.wakeword.wakeword_config import WakewordConfig
from tests.recipe_inputs import wakeword_config


def parsed(root: Path, **keys: object) -> WakewordConfig:
    raw = wakeword_config(root, **keys)
    return WakewordConfig.model_validate({**raw.pop("pipeline"), **raw})


def test_aliases_change_the_identity_only_when_set(tmp_path: Path) -> None:
    assert "aliases" not in parsed(tmp_path).identity()
    assert parsed(tmp_path, aliases=["자비스"]).identity()["aliases"] == ["자비스"]


def test_an_alias_without_words_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no words"):
        parsed(tmp_path, aliases=["!"])
