"""Config keys every recipe shares; a recipe subclasses BaseConfig and adds its own sections."""

from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, SerializerFunctionWrapHandler, field_validator, model_serializer, model_validator

NAME = r"^[A-Za-z0-9._-]+$"
Organization = Literal["Personal", "Company"]
TaskType = Literal["Generate Data", "Model Tuning", "Evaluation"]


class MissingLabels(ValueError):
    pass


def task_type_of(recipe: str) -> TaskType:
    """By the names the registry uses: `data_*`, `evaluation_*`, and every other recipe builds a model."""
    if recipe.startswith("data_"):
        return "Generate Data"
    return "Evaluation" if recipe.startswith("evaluation_") else "Model Tuning"


class Section(BaseModel):
    """A config section: an unknown key is an error, so a typo cannot silently fall back to a default."""
    model_config = ConfigDict(extra="forbid")
    # Keys added after experiments already ran: left out of the dump (and so of every fingerprint) while they hold
    # their default, so the experiments from before the key keep their directories and are not trained again.
    added_keys: ClassVar[frozenset[str]] = frozenset()

    @model_serializer(mode="wrap")
    def _without_unset_added_keys(self, handler: SerializerFunctionWrapHandler) -> Any:
        dumped = handler(self)
        if self.added_keys and isinstance(dumped, dict):
            fields = type(self).model_fields
            for key in self.added_keys:
                if key in dumped and getattr(self, key) == fields[key].get_default(call_default_factory=True):
                    dumped.pop(key)
        return dumped


class Labels(Section):
    """Where the monitor page files an experiment. They never change what is built, nor the experiment's key."""
    organization: Organization = "Personal"
    category: str | None = Field(default=None, max_length=60, description="The work the experiment belongs to, in your own words")
    task_type: TaskType | None = Field(default=None, description="What the recipe does; a run is refused without it")

    @field_validator("category")
    @classmethod
    def _one_line(cls, value: str | None) -> str | None:
        line = " ".join((value or "").split())
        return None if line.lower() in {"", "none"} else line


class BaseConfig(Labels):
    # Keys that say how to run, not what to build: they never change the experiment directory or a stage fingerprint.
    identity_exclude: ClassVar[frozenset[str]] = frozenset({"stages", "output_dir", *Labels.model_fields})

    recipe: str = Field(description="Which pipeline builds this model; see `llmclick recipes`")
    name: str = Field(min_length=1, pattern=NAME)
    seed: int = 20260920
    output_dir: str = "./output"
    device: Literal["cuda", "mps", "cpu"] | None = None
    stages: list[str] | None = Field(default=None, description="Stages to run, in the recipe's order; default all")

    @model_validator(mode="after")
    def _fitting_task_type(self) -> "BaseConfig":
        if self.task_type not in {None, task_type_of(self.recipe)}:
            raise ValueError(f"task_type is {self.task_type!r}, but {self.recipe} is {task_type_of(self.recipe)!r}")
        return self

    def require_labels(self) -> None:
        """Asked of a new run, not of every config: experiments from before the labels are still read and evaluated."""
        if self.task_type is None:
            raise MissingLabels(f"task_type is missing: add `task_type: {task_type_of(self.recipe)}` under `pipeline:` "
                                "(optional beside it: `organization: Personal` or `Company`, and `category`)")

    def section(self, name: str) -> Any:
        """A JSON-safe view of one section, used to fingerprint stages."""
        value = getattr(self, name)
        return value.model_dump(mode="json") if isinstance(value, BaseModel) else value

    def identity(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude=set(self.identity_exclude))

    def paths(self) -> list[str]:
        """Every local path this config reads or writes; a recipe adds its own. The API confines them to `API_PATHS`."""
        return [self.output_dir]
