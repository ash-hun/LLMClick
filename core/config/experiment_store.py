"""Where results live: stage directories named by fingerprint and shared, experiment directories that point at them."""

import os
import logging
import threading
from pathlib import Path
from typing import Any
from collections.abc import Iterator
from contextlib import contextmanager

import yaml
from pydantic import ValidationError

from core.file_store import read_json, sha256_json, write_json
from core.logger import file_handler
from core.config.config_schema import BaseConfig, Labels

HASH_LENGTH = 8
STAGE_HASH_LENGTH = 12
STORE = "_stages"
DONE = "stage.json"
PROGRESS = "progress.json"         # in the experiment directory: how far its latest run is
PROGRESS_LOCK = "progress.json.lock"   # held for as long as the run that writes it
TRAINING_LOG = "training.jsonl"    # in a training stage's directory: one line per step


def config_hash(config: BaseConfig) -> str:
    return sha256_json(config.identity())[:HASH_LENGTH]


def read_config(path: Path) -> dict[str, Any]:
    """An experiment's `config.yaml`; empty when there is none, or it is being written."""
    try:
        config = yaml.safe_load(path.read_text())
    except (FileNotFoundError, yaml.YAMLError):
        return {}
    return config if isinstance(config, dict) else {}


def labels_in(config: dict[str, Any]) -> Labels:
    """Those the config states (`model_fields_set`), the defaults for the rest or when somebody edited them into nonsense."""
    try:
        return Labels.model_validate({name: config[name] for name in Labels.model_fields if name in config})
    except ValidationError:
        return Labels()


class Experiment[ConfigT: BaseConfig]:
    def __init__(self, config: ConfigT) -> None:
        self.key = f"{config.name}-{config_hash(config)}"
        self.root = Path(config.output_dir) / self.key
        self.store = Path(config.output_dir) / STORE
        self.manifest_path = self.root / "manifest.json"
        # labels said once are kept: a rerun that leaves them out does not move the experiment to another category
        said = labels_in(read_config(self.root / "config.yaml")).model_dump(exclude_unset=True, exclude=config.model_fields_set)
        self.config = config.model_copy(update=said)

    def ensure(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        dumped = yaml.safe_dump(self.config.model_dump(mode="json"), sort_keys=True, allow_unicode=True)
        config_file = self.root / "config.yaml"
        if not config_file.exists() or config_file.read_text() != dumped:
            config_file.write_text(dumped)
        if not self.manifest_path.exists():
            write_json(self.manifest_path, {"key": self.key, "recipe": self.config.recipe, "stages": {}})
        return self.root

    def manifest(self) -> dict[str, Any]:
        manifest: dict[str, Any] = read_json(self.manifest_path)
        return manifest

    def stage_dir(self, stage: str, fingerprint: str) -> Path:
        """The same stage with the same inputs lands in the same directory, whichever experiment asks."""
        return self.store / f"{stage}-{fingerprint[:STAGE_HASH_LENGTH]}"

    def stage_outputs(self, workdir: Path, fingerprint: str) -> dict[str, Any] | None:
        """Outputs recorded in this stage directory if it finished with the same inputs and its files still exist."""
        marker = workdir / DONE
        if not marker.exists():
            return None
        entry = read_json(marker)
        if entry["fingerprint"] != fingerprint:
            return None
        outputs: dict[str, Any] = entry["outputs"]
        inside = [value for value in outputs.values() if isinstance(value, str) and value.startswith(str(workdir))]
        return outputs if all(Path(value).exists() for value in inside) else None

    def mark_done(self, workdir: Path, fingerprint: str, outputs: dict[str, Any]) -> dict[str, Any]:
        """Record the stage as finished and return its outputs as stored, so a first run and a cached run agree."""
        write_json(workdir / DONE, {"fingerprint": fingerprint, "outputs": outputs})
        stored: dict[str, Any] = read_json(workdir / DONE)["outputs"]
        return stored

    def link(self, stage: str, fingerprint: str, workdir: Path, outputs: dict[str, Any]) -> None:
        """Point this experiment at a finished stage: a manifest entry and `<experiment>/<stage>` -> stage directory."""
        manifest = self.manifest()
        entry = {"fingerprint": fingerprint, "directory": str(workdir), "outputs": outputs}
        if manifest["stages"].get(stage) != entry:
            manifest["stages"][stage] = entry
            write_json(self.manifest_path, manifest)
        link = self.root / stage
        target = os.path.relpath(workdir, self.root)
        if link.is_symlink() and os.readlink(link) == target:
            return
        if link.is_symlink():
            link.unlink()
        link.symlink_to(target)

    @contextmanager
    def logging(self) -> Iterator[None]:
        """Copy this run's log records to `<experiment>/pipeline.log` for the duration of one run only. Only records
        from the thread that runs the pipeline are copied: the API runs several jobs at once in one process, each
        on its own worker thread, and the root logger is shared by all of them."""
        handler = file_handler(self.root / "pipeline.log")
        thread = threading.get_ident()
        handler.addFilter(lambda record: record.thread == thread)
        logging.getLogger().addHandler(handler)
        try:
            yield
        finally:
            logging.getLogger().removeHandler(handler)
            handler.close()
