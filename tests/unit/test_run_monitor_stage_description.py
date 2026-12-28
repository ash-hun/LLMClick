"""`run_monitor`: every stage a recipe can run is described, in the recipe's own words where its name misleads."""

import pytest

from core.api.stage_description import OF_RECIPE, stage_description
from core.recipe_registry import RECIPES, load_channels

NAMED_PER_RUN = {"benchmark", "mteb", "decision"}  # class names: a run names these stages `score`, `score:*`, `decision:*` or `embedding:*`


def test_every_stage_of_every_recipe_is_described() -> None:
    load_channels()
    stages = [(recipe, stage.name) for recipe in RECIPES.names() for stage in RECIPES.get(recipe).stage_classes]
    assert [pair for pair in stages if pair[1] not in NAMED_PER_RUN and stage_description(*pair) is None] == []
    assert set(OF_RECIPE) <= set(RECIPES.names())


@pytest.mark.parametrize("stage", ["questions", "rows:base", "score:base:gsm8k", "decision:base", "embedding:base:STS12"])
def test_stages_named_per_run_are_described(stage: str) -> None:
    assert stage_description("evaluation_compare", stage) == OF_RECIPE["evaluation_compare"][stage.split(":")[0]]


def test_a_stage_that_trains_nothing_says_so() -> None:
    assert stage_description("llm_quantize", "train") != stage_description("llm_sft", "train")


def test_an_unknown_stage_has_none() -> None:
    assert stage_description("llm_sft", "mystery") is None
