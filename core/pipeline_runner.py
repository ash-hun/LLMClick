"""The one pipeline runner: a recipe declares its stages, this runs them in order and skips what is already built."""

from pathlib import Path
from typing import Any, ClassVar, Generic

import yaml

from core.config.experiment_store import Experiment
from core.recipe_registry import RECIPES, load_channels
from core.stage_base import ConfigT, Outputs, Stage
from core.file_store import locked, sha256_json
from core.config.config_schema import BaseConfig
from core.progress_reporter import Progress
from core.run_recorder import RunRecorder
from core.logger import get_logger

logger = get_logger(__name__)


class Pipeline(Generic[ConfigT]):
    kind: ClassVar[str]                                  # the `pipeline.recipe` key
    config_class: ClassVar[type[BaseConfig]]
    stage_classes: ClassVar[tuple[type[Stage[Any]], ...]]  # in execution order

    def __init__(self, config: ConfigT, progress: Progress | None = None) -> None:
        self.experiment = Experiment(config)
        self.config = self.experiment.config
        self.progress: Progress = RunRecorder(progress or Progress(), self.experiment.root, self.kind)
        self.stages = self.build_stages()
        seen: set[str] = set()
        for name, stage in self.stages.items():
            missing = [other for other in stage.dependencies() if other not in seen]
            if missing:
                raise TypeError(f"{type(self).__name__}: stage {name!r} requires later or unknown stages {missing}")
            seen.add(name)
        self.selected = self.select(config.stages)
        self._fingerprints: dict[str, str] = {}

    def build_stages(self) -> dict[str, Stage[Any]]:
        """One instance per stage class, in order; a recipe whose stages depend on the config overrides this."""
        return {cls.name: cls(self.config, self.progress) for cls in self.stage_classes}

    @classmethod
    def check(cls) -> None:
        """A recipe is well formed when stage names are unique and every stage only reads earlier ones."""
        seen: set[str] = set()
        for stage in cls.stage_classes:
            missing = [name for name in stage.requires if name not in seen]
            if stage.name in seen or missing:
                raise TypeError(f"{cls.__name__}: stage {stage.name!r} is duplicated or requires later stages {missing}")
            seen.add(stage.name)

    @classmethod
    def stage_names(cls) -> list[str]:
        return [stage.name for stage in cls.stage_classes]

    @classmethod
    def catalogue(cls) -> dict[str, list[str]]:
        return {"stages": cls.stage_names()}

    def select(self, wanted: list[str] | None) -> list[str]:
        """The stages this run was asked for, in the recipe's order."""
        names = list(self.stages)
        unknown = [name for name in wanted or [] if name not in names]
        if unknown:
            raise ValueError(f"Unknown stages {unknown} for recipe {self.kind!r}; choose from {names}")
        return names if wanted is None else [name for name in names if name in wanted]

    def plan(self) -> list[str]:
        """The selected stages plus everything they read, in the recipe's order."""
        needed: set[str] = set()

        def add(name: str) -> None:
            if name not in needed:
                needed.add(name)
                for dependency in self.stages[name].dependencies():
                    add(dependency)

        for name in self.selected:
            add(name)
        return [name for name in self.stages if name in needed]

    def fingerprint(self, name: str) -> str:
        """A pure function of the config: the stage, its own inputs and the fingerprints of the stages it reads."""
        if name not in self._fingerprints:
            stage = self.stages[name]
            upstream = [self.fingerprint(dependency) for dependency in stage.dependencies()]
            owner = [stage.scope] if stage.scope else [self.kind, name]
            self._fingerprints[name] = sha256_json([owner, stage.version, stage.identity(), upstream])
        return self._fingerprints[name]

    def run_stage(self, name: str, done: dict[str, Outputs]) -> Outputs:
        stage, key = self.stages[name], self.fingerprint(name)
        workdir = self.experiment.stage_dir(stage.scope or name, key)
        self.progress.stage_started(name, workdir)

        def waiting() -> None:  # another run (CLI or job) holds this stage; its result is reused when it is done
            logger.info("stage_blocked", experiment=self.experiment.key, stage=name, reason="another run is building it")
            self.progress.stage_blocked()

        try:
            # The lock makes "is it built?" and "build it" one step, across threads and processes.
            with locked(workdir.parent / f"{workdir.name}.lock", waiting):
                outputs = self.experiment.stage_outputs(workdir, key)
                status = "cached"
                if outputs is None:
                    logger.info("stage_started", experiment=self.experiment.key, stage=name)
                    workdir.mkdir(parents=True, exist_ok=True)
                    outputs = stage.run(workdir, {dependency: done[dependency] for dependency in stage.dependencies()})
                    outputs = self.experiment.mark_done(workdir, key, outputs)
                    status = "done"
        except BaseException:
            self.progress.stage_finished(name, "failed")
            raise
        logger.info("stage_finished", experiment=self.experiment.key, stage=name, status=status)
        self.experiment.link(name, key, workdir, outputs)
        self.progress.stage_finished(name, status)
        return outputs

    def run(self) -> dict[str, Any]:
        experiment = self.experiment
        experiment.ensure()
        plan = self.plan()
        done: dict[str, Outputs] = {}
        error: BaseException | None = None
        self.progress.begin(experiment.key, {name: self.stages[name].dependencies() for name in plan})
        try:
            with experiment.logging():
                for name in plan:
                    done[name] = self.run_stage(name, done)
        except BaseException as raised:
            error = raised
            raise
        finally:
            self.progress.end(error)
        return {"experiment": experiment.key, "directory": str(experiment.root), "stages": done}


def recipe(cls: type[Pipeline[Any]]) -> type[Pipeline[Any]]:
    """Class decorator: check the stage graph and make the pipeline selectable as `pipeline.recipe: <kind>`."""
    cls.check()
    registered: type[Pipeline[Any]] = RECIPES.register(cls.kind)(cls)
    return registered


def flat(raw: dict[str, Any]) -> dict[str, Any]:
    """A config in the shape of the YAML, its optional `pipeline:` block beside the sections."""
    return {**raw.get("pipeline", {}), **{key: value for key, value in raw.items() if key != "pipeline"}}


def build(raw: dict[str, Any], progress: Progress | None = None) -> Pipeline[Any]:
    """A config (YAML shape: optional `pipeline:` block plus sections) -> its recipe's pipeline, validated."""
    load_channels()
    merged = flat(raw)
    kind = merged.get("recipe")
    if not isinstance(kind, str) or kind not in RECIPES:
        raise ValueError(f"pipeline.recipe is {kind!r}; registered: {RECIPES.names()}")
    cls: type[Pipeline[Any]] = RECIPES.get(kind)
    return cls(cls.config_class(**merged), progress)


def read(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text()) or {}


def load(path: str | Path, progress: Progress | None = None) -> Pipeline[Any]:
    return build(read(path), progress)
