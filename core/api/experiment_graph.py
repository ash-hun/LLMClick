"""Which experiments and files an experiment reads, and which read it, taken from the paths in their `config.yaml`."""

import os
from typing import Any
from pathlib import Path
from dataclasses import dataclass
from collections.abc import Iterator

import yaml

PATH_LENGTH = 300   # configs also hold prompts, which contain slashes too


@dataclass(frozen=True)
class Sources:
    experiments: tuple[str, ...]
    files: tuple[str, ...]


def strings(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        for item in value:
            yield from strings(item)
    elif isinstance(value, str):
        yield value


class ExperimentGraph:
    """Reads the configs under one output directory; a config is parsed again only when its file changed."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.parsed: dict[Path, tuple[int, list[str]]] = {}

    def sources(self, experiment: str) -> Sources:
        experiments: set[str] = set()
        files: set[str] = set()
        for text in self._paths(self.root / experiment / "config.yaml"):
            # Links are not followed: `<experiment>/select` is a link into `_stages`, which would lose the experiment.
            path = Path(os.path.abspath(text))
            inside = path.relative_to(self.root).parts if path.is_relative_to(self.root) else ()
            if inside and (self.root / inside[0] / "manifest.json").is_file():
                experiments.add(inside[0])
            elif os.path.isfile(path):
                files.add(text)
        return Sources(tuple(sorted(experiments - {experiment})), tuple(sorted(files)))

    def readers(self, experiment: str) -> list[str]:
        """The experiments that read `experiment`."""
        others = sorted(path.parent.name for path in self.root.glob("*/manifest.json"))
        return [other for other in others if experiment in self.sources(other).experiments]

    def _paths(self, config: Path) -> list[str]:
        try:
            changed = config.stat().st_mtime_ns
            if config not in self.parsed or self.parsed[config][0] != changed:
                found = strings(yaml.safe_load(config.read_text()))
                self.parsed[config] = (changed, [text for text in found if "/" in text and "\n" not in text and len(text) <= PATH_LENGTH])
        except (OSError, yaml.YAMLError):   # no config, or one that is being written
            return []
        return self.parsed[config][1]
