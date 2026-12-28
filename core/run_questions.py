"""Asks at the terminal for what a config does not say about the experiment: its name, organization, category and task type."""

import re
import sys
from typing import Any, get_args

from core.config.config_schema import NAME, MissingLabels, Organization, TaskType, task_type_of
from core.pipeline_runner import build, flat


def ask(question: str) -> str:
    print(question, end=" ", file=sys.stderr, flush=True)  # stdout is the result, which may be piped to a file
    line = sys.stdin.readline()
    if not line:
        raise MissingLabels("the input ended before every question was answered")
    return line.strip()


def choose(label: str, options: tuple[str, ...], default: str | None = None) -> str:
    """One of the options, by its number or its name."""
    listed = ", ".join(f"{number} {option}" for number, option in enumerate(options, 1))
    answers = {str(number): option for number, option in enumerate(options, 1)} | {option.lower(): option for option in options}
    while True:
        answer = ask(f"{label} ({listed})" + (f" [{default}]:" if default else ", required:"))
        chosen = answers.get(answer.lower()) if answer else default
        if chosen is not None:
            return chosen


def ask_name() -> str:
    while True:
        name = ask("Experiment ID (letters, digits, . _ -; a hash of the config is added), required:")
        if re.fullmatch(NAME, name):
            return name


def ask_task_type(recipe: str) -> str:
    fitting = task_type_of(recipe)
    while True:
        chosen = choose("Task Type", get_args(TaskType))
        if chosen == fitting:
            return chosen
        print(f"{recipe} is {fitting}, not {chosen}.", file=sys.stderr)


def completed(raw: dict[str, Any]) -> dict[str, Any]:
    """The config with an answer for all it leaves out. What an earlier run of the same experiment said is not asked again."""
    given = flat(raw)
    if "name" not in given:
        given["name"] = ask_name()
    known = build(given).config.model_fields_set
    if "organization" not in known:
        given["organization"] = choose("Organization", get_args(Organization), "Personal")
    if "category" not in known:
        given["category"] = ask("Category, such as Gateway Routing [None]:")
    if "task_type" not in known:
        given["task_type"] = ask_task_type(given["recipe"])
    return given
