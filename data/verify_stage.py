"""Stage `verify`: cheap checks first (schema, the sorry rule, a reward, majority agreement), the judge last; every
rejection keeps its reason."""

import re
import json
from pathlib import Path
from typing import Any, ClassVar
from collections.abc import Callable

from core.stage_base import Outputs, Stage
from data.data_config import DecisionQuestion, ScoredQuestion, SyntheticConfig
from data.prompts_stage import spend
from data.respond_stage import CANDIDATES
from data.select_stage import decision_row
from data.row_store import Row, cached, keep, key, normalized, read_rows, trail, write_rows
from data.teacher_client import Teacher, teacher_from
from modeling.llm.methods.grpo_reward import REWARDS, last_number

VERIFIED = "verified.jsonl"
REJECTED = "rejected.jsonl"
SCORE = re.compile(r"\d+(?:\.\d+)?")
JUDGE = ("{rubric}\n\nRequest:\n{instruction}\n\nAnswer:\n{text}\n\nReply with a single integer score from 1 (worst) to 10 (best) "
         "and nothing else.")


def sorry_short(text: str, words: int) -> bool:
    """Evol-Instruct rule 2: an apology under `words` words means the prompt could not be answered."""
    return "sorry" in text.lower() and len(text.split()) < words


def extracted(text: str, how: str) -> str | None:
    if how == "last_number":
        number = last_number(text)
        return None if number is None else repr(number)
    return normalized(text)


def majority_keys(rows: list[Row], how: str, read: Callable[[Row], str | None] | None = None) -> dict[str, str | None]:
    """Per prompt, the most common extracted answer among its candidates (ties broken by the smaller key); `read`
    gives what is counted instead of the answer text."""
    by_prompt: dict[str, dict[str, int]] = {}
    for row in rows:
        counted = row["text"] if read is None else read(row)
        value = None if counted is None else extracted(counted, how)
        if value is not None:
            counts = by_prompt.setdefault(row["prompt_id"], {})
            counts[value] = counts.get(value, 0) + 1
    return {prompt: max(sorted(counts), key=lambda v: counts[v]) if counts else None for prompt, counts in by_prompt.items()}


def json_object(text: str) -> dict[str, Any] | None:
    """The JSON object in a teacher's answer, code fences and words around it ignored; None when there is none."""
    start, end = text.find("{"), text.rfind("}")
    try:
        found = json.loads(text[start:end + 1]) if 0 <= start < end else None
    except json.JSONDecodeError:
        return None
    return found if isinstance(found, dict) else None


def labels_of(text: str, question: DecisionQuestion, scored: ScoredQuestion) -> tuple[dict[str, str], dict[str, int]]:
    """Pure: (labels, points) from a teacher's JSON answer {<question.name>: label, <scored.name>: {signal: points}}:
    the decision's label as written, the scored question's from its points. ValueError says what is wrong."""
    found = json_object(text)
    if found is None:
        raise ValueError("no JSON object in the answer")
    label = found.get(question.name)
    if label not in question.criteria:
        raise ValueError(f"{question.name} is {label!r}, not one of {list(question.criteria)}")
    given = found.get(scored.name)
    if not isinstance(given, dict):
        raise ValueError(f"{scored.name} is not an object of points per signal")
    points: dict[str, int] = {}
    for signal in scored.signals:
        value = given.get(signal)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value) or not 0 <= value <= scored.max_points:
            raise ValueError(f"{scored.name}.{signal} is {value!r}, not a whole number from 0 to {scored.max_points}")
        points[signal] = int(value)
    return {question.name: str(label), scored.name: scored.label(points)}, points


def assembled(row: Row, recipe: str, question: DecisionQuestion | None = None, scored: ScoredQuestion | None = None) -> Row:
    """The candidate as the target recipe's row, for its `check`."""
    content = f"{row['context']}\n\n{row['instruction']}" if row.get("context") else row["instruction"]
    if recipe == "llm_decision_sft":
        if question is None:
            raise ValueError("verify.schema_recipe llm_decision_sft needs select.decision")
        return decision_row(row, question, scored)
    if recipe == "llm_sft":
        return {"messages": [{"role": "user", "content": content}, {"role": "assistant", "content": row["text"]}]}
    if recipe == "llm_instruction":
        return {"instruction": row["instruction"], **({"input": row["context"]} if row.get("context") else {}), "output": row["text"]}
    if recipe == "llm_grpo":
        return {"prompt": content, "answer": row.get("answer", "")}
    if recipe == "llm_kto":
        return {"prompt": content, "completion": row["text"], "label": True}
    raise ValueError(f"verify.schema_recipe {recipe!r} is not a recipe this stage can assemble")


def schema_error(row: Row, recipe: str, question: DecisionQuestion | None = None, scored: ScoredQuestion | None = None) -> str | None:
    from core.recipe_registry import RECIPES, load_channels
    load_channels()
    config_class = RECIPES.get(recipe).config_class
    method = config_class.method_class(config_class.model_fields["method"].default_factory(), None)
    try:
        method.check(assembled(row, recipe, question, scored))
    except (KeyError, TypeError, ValueError) as error:
        return str(error)
    return None


class VerifyStage(Stage[SyntheticConfig]):
    name: ClassVar[str] = "verify"
    requires: ClassVar[tuple[str, ...]] = ("respond",)
    sections: ClassVar[tuple[str, ...]] = ("verify", "seed")

    def identity(self) -> Any:
        judge = self.config.verify.judge
        return [super().identity(), teacher_from(judge.teacher or self.config.teacher).identity() if judge else None]

    def judged(self, workdir: Path, teacher: Teacher, row: Row) -> float:
        settings = self.config.verify.judge
        assert settings is not None
        identifier = key("judge", row["id"], teacher.identity(), settings.rubric)
        entry = cached(workdir / "cache", identifier)
        if entry is None:
            completion = teacher.complete([{"role": "user", "content": JUDGE.format(rubric=settings.rubric, instruction=row["instruction"], text=row["text"])}],
                                          max_tokens=settings.max_tokens, temperature=0.0, seed=self.config.seed)
            match = SCORE.search(completion.text)
            entry = keep(workdir / "cache", identifier, {"score": float(match.group()) if match else 0.0, "raw": completion.text,
                                                         "cost": {"input": completion.input_tokens, "output": completion.output_tokens,
                                                                  "usd": completion.cost_usd, "calls": 1}})
        return float(entry["score"])

    def run(self, workdir: Path, inputs: dict[str, Outputs]) -> Outputs:
        config, settings = self.config, self.config.verify
        question, scored = config.select.decision, config.select.scored
        rows = read_rows(Path(inputs["respond"]["rows"]))
        judge = teacher_from(settings.judge.teacher or config.teacher) if settings.judge else None
        reward = REWARDS.get(settings.reward.name) if settings.reward else None
        read = None
        if scored is not None:
            assert question is not None  # the config validator pairs them
            for row in rows:  # an answer that gives no labels joins no majority
                try:
                    row["labels"], row["points"] = labels_of(row["text"], question, scored)
                except ValueError as problem:
                    row["unlabelled"] = str(problem)

            def read(row: Row) -> str | None:
                labels: dict[str, str] | None = row.get("labels")
                return None if labels is None else labels[scored.name]
        majority = majority_keys(rows, settings.majority, read) if settings.majority else {}
        verified: list[Row] = []
        rejected: list[Row] = []
        reasons: dict[str, int] = {}

        def reject(row: Row, reason: str) -> None:
            reasons[reason] = reasons.get(reason, 0) + 1
            rejected.append({**row, "rejected": reason})

        for done, row in enumerate(rows):
            self.progress.update(done, len(rows), "verifying")
            if not row["text"].strip():
                reject(row, "empty")
                continue
            if sorry_short(row["text"], settings.sorry_words):
                reject(row, "sorry")
                continue
            if "unlabelled" in row:
                reject(row, f"labels: {row.pop('unlabelled')}")
                continue
            if settings.schema_recipe and (error := schema_error(row, settings.schema_recipe, question, scored)):
                reject(row, f"schema: {error}")
                continue
            # with a scored question the reward reads the decision's label and the majority counts the scored one
            answer = row["labels"][question.name] if scored is not None and question is not None else row["text"]
            if reward is not None:
                if row.get("answer") is None:
                    reject(row, "reward: no reference answer")
                    continue
                row["reward"] = float(reward(answer, {"answer": row["answer"]}, settings.reward.params if settings.reward else {}))
                if row["reward"] <= 0:
                    reject(row, "reward")
                    continue
            if settings.majority:
                agreed = majority.get(row["prompt_id"])
                counted = row["text"] if read is None else read(row)
                if agreed is None or counted is None or extracted(counted, settings.majority) != agreed:
                    reject(row, "majority")
                    continue
            if judge is not None:
                row["score"] = self.judged(workdir, judge, row)
                if row["score"] < settings.judge.min_score:  # type: ignore[union-attr]
                    reject(row, "judge")
                    continue
            verified.append(row)
        self.progress.update(len(rows), len(rows))
        write_rows(workdir / VERIFIED, verified)
        write_rows(workdir / REJECTED, rejected)
        summary = {"count": len(verified), "rejected": len(rejected), "reasons": reasons, **spend(workdir)}
        return {"rows": str(workdir / VERIFIED), "rejected_rows": str(workdir / REJECTED), **summary, "trail": trail(inputs, self.name, summary)}


__all__ = ["CANDIDATES", "REJECTED", "VERIFIED", "VerifyStage", "assembled", "labels_of", "majority_keys", "sorry_short"]
