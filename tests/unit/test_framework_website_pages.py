"""The documentation site's page list (`website/scripts/sync.py`): no recipe without a page, no page missing from the menu."""

import re
import importlib.util
from types import ModuleType
from pathlib import Path

import yaml
import pytest

from core.recipe_registry import RECIPES, load_channels

SITE = Path(__file__).resolve().parents[2] / "website"


@pytest.fixture(scope="module")
def sync() -> ModuleType:
    spec = importlib.util.spec_from_file_location("website_sync", SITE / "scripts" / "sync.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def undocumented(names: list[str], intros: list[str]) -> list[str]:
    """Recipes that no intro names in its `#` heading."""
    titles = [line for intro in intros for line in intro.split("\n") if line.startswith("# ")]
    return [name for name in names if not any(f"`{name}`" in title for title in titles)]


def test_every_recipe_has_a_page(sync: ModuleType) -> None:
    load_channels()
    intros = [(SITE / "intros" / f"{intro}.md").read_text() for intro, _ in sync.PAGES.values()]
    assert undocumented(list(RECIPES.names()), intros) == []
    assert undocumented(["llm_unwritten"], intros) == ["llm_unwritten"]


def test_the_menu_lists_every_page_once(sync: ModuleType) -> None:
    listed = re.findall(r"'([a-z-]+(?:/[a-z-]+)*)'", (SITE / "sidebars.js").read_text().split("docs: [", 1)[1])
    pages = {*sync.PAGES, *sync.GENERATED}
    assert sorted(entry for entry in listed if entry not in {"category", "doc"}) == sorted(pages)


def test_every_polygon_figure_is_complete(sync: ModuleType) -> None:
    figures = [figure for path in sorted((SITE / "data").glob("*.yaml")) for figure in yaml.safe_load(path.read_text())["figures"]]
    assert len({figure["id"] for figure in figures}) == len(figures)
    assert all(len(values) == len(figure["models"]) for figure in figures for values in figure["scores"].values())
    with pytest.raises(KeyError):
        sync.included("<!-- polygon: no-such-figure -->")
