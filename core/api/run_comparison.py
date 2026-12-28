"""Sets experiments of one recipe beside a baseline: their final scores, the settings that differ, the data they used."""

import math
from typing import Any
from collections.abc import Iterator

from core.api.api_schema import Comparison, MetricRow, Score, SettingRow
from core.config.config_schema import Labels
from core.api.run_store import RunStore
from core.score_verdict import verdict

STDERR = "_stderr"
UNIDENTIFYING = {"name", "output_dir", "stages", "tracker", *Labels.model_fields}   # how a run is called and carried out, not what it builds


class OtherRecipe(ValueError):
    pass


def leaves(value: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    """`{"a": {"b": [1]}}` -> `("a.b.0", 1)`; an empty dict or list is a value of its own."""
    items = list(value.items()) if isinstance(value, dict) else list(enumerate(value)) if isinstance(value, list) else []
    if not items:
        yield path, value
    for key, inner in items:
        yield from leaves(inner, f"{path}.{key}" if path else str(key))


def scores(outputs: Any) -> dict[str, Score]:
    """The finite numbers of one result, each with its standard error when the result gives one."""
    numbers = {name: float(value) for name, value in leaves(outputs) if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)}
    return {name: Score(value=value, stderr=numbers.get(name + STDERR)) for name, value in numbers.items() if not name.endswith(STDERR)}


class RunComparison:
    def __init__(self, store: RunStore) -> None:
        self.store = store

    def compare(self, baseline: str, others: list[str]) -> Comparison:
        names = list(dict.fromkeys([baseline, *others]))
        runs = [self.store.summary(name) for name in names]
        for run in runs:
            if run.recipe != runs[0].recipe:
                raise OtherRecipe(f"{run.experiment} was built by {run.recipe}, the baseline {baseline} by {runs[0].recipe}")
        results = [self._scores(name) for name in names]
        settings = [self._settings(name) for name in names]
        keys = list(dict.fromkeys(key for each in settings for key in each))
        differing = [key for key in keys if any(each.get(key) != settings[0].get(key) for each in settings)]
        return Comparison(recipe=runs[0].recipe, runs=runs, metrics=[self._row(name, results) for name in dict.fromkeys(name for each in results for name in each)],
                          settings=[SettingRow(key=key, values=[each.get(key) for each in settings]) for key in sorted(differing)],
                          same_settings=len(keys) - len(differing), same_data=self._same_data(names))

    def _row(self, name: str, results: list[dict[str, Score]]) -> MetricRow:
        found, base = [each.get(name) for each in results], results[0].get(name)
        for score in found[1:]:
            if score is not None and base is not None:
                judged = verdict(score.value, base.value, score.stderr, base.stderr)
                score.delta, score.margin, score.decided = judged["delta"], judged.get("margin"), judged["decided"]
        return MetricRow(name=name, scores=found)

    def _scores(self, experiment: str) -> dict[str, Score]:
        """What the recipe's last stage measured: `validate` of a training, `report` of an evaluation."""
        stages = self.store.manifest(experiment).get("stages", {})
        measured = stages.get("validate", {}).get("outputs", {}).get("metrics") or stages.get("report", {}).get("outputs", {}).get("scores")
        return scores(measured or {})

    def _settings(self, experiment: str) -> dict[str, Any]:
        config = {key: value for key, value in self.store.config(experiment).items() if key not in UNIDENTIFYING}
        return dict(leaves(config)) if config else {}

    def _same_data(self, names: list[str]) -> list[bool | None]:
        """Against the baseline, by the fingerprint of the data stage; null when either run has none."""
        prints = [self.store.manifest(name).get("stages", {}).get("data", {}).get("fingerprint") for name in names]
        return [None if each is None or prints[0] is None else each == prints[0] for each in prints]
