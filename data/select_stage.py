"""Stage `select`: duplicates and leaks out, the rows assembled in the target recipe's format, the manifest written."""

from pathlib import Path
from typing import Any, ClassVar

from core.stage_base import Outputs, Stage
from core.file_store import write_json
from data.data_config import DecisionQuestion, ScoredQuestion, SyntheticConfig
from data.row_store import Row, key, normalized, read_rows, trail, write_rows
from data.teacher_client import teacher_from
from evaluation.contamination_check import shingles, texts_of
from modeling.tuning.row_sources import SOURCES

ROWS = "rows.jsonl"
MANIFEST = "manifest.json"


def text_of(row: Row) -> str:
    return f"{row.get('context', '')} {row['instruction']} {row['text']}"


class LeakIndex:
    """Evaluation items by their word n-grams; a row leaks an item when it holds at least `threshold` of the
    item's n-grams, whatever else the row contains."""

    def __init__(self, items: list[Any], ngram: int, threshold: float) -> None:
        self.ngram, self.threshold = ngram, threshold
        self.index: dict[int, set[int]] = {}
        self.sizes: list[int] = []
        for number, item in enumerate(items):
            grams = set(shingles(" ".join(texts_of(item)), ngram))
            self.sizes.append(len(grams))
            for gram in grams:
                self.index.setdefault(gram, set()).add(number)

    def leaks(self, text: str) -> bool:
        hits: dict[int, int] = {}
        for gram in set(shingles(text, self.ngram)):
            for number in self.index.get(gram, ()):
                hits[number] = hits.get(number, 0) + 1
        return any(self.sizes[number] and count / self.sizes[number] >= self.threshold for number, count in hits.items())


def decision_row(row: Row, question: DecisionQuestion, scored: ScoredQuestion | None = None) -> Row:
    """Pure: a prompt as a Jev record: the request is the state, its `answer` the label of the one question; with a
    scored question, the label verification read from the teacher's answer (`labels`) is the second question's."""
    state = f"{row['context']}\n\n{row['instruction']}" if row.get("context") else row["instruction"]
    if row.get("answer") not in question.criteria:
        raise ValueError(f"label {row.get('answer')!r} is not an option of {question.name!r}: {list(question.criteria)}")
    questions = {question.name: {"type": "choice", "instructions": question.instructions, "criteria": dict(question.criteria),
                                 "label": row["answer"]}}
    if scored is not None:
        label = (row.get("labels") or {}).get(scored.name)
        if label not in scored.criteria:
            raise ValueError(f"label {label!r} is not an option of {scored.name!r}: {list(scored.criteria)}")
        questions[scored.name] = {"type": "choice", "instructions": scored.instructions, "criteria": dict(scored.criteria), "label": label}
    return {"state": state, "questions": questions}


def best_first(group: list[Row]) -> list[Row]:
    """A prompt's verified answers, best first: by judge score, then reward, then the sample order."""
    return sorted(group, key=lambda row: (-float(row.get("score", 0)), -float(row.get("reward", 0)), int(row["sample"])))


def assemble(kind: str, group: list[Row], margin: float, question: DecisionQuestion | None = None,
             scored: ScoredQuestion | None = None) -> Row | None:
    """Pure: one training row from a prompt's verified answers, or None when the kind cannot be made from them. A
    decision row takes the prompt's label, which verification checked the teacher's answers agree with."""
    ranked = best_first(group)
    top = ranked[0]
    if kind == "decision":
        assert question is not None
        return decision_row(top, question, scored)
    content = f"{top['context']}\n\n{top['instruction']}" if top.get("context") else top["instruction"]
    if kind == "sft":
        reasoning = {"reasoning_content": top["reasoning"]} if top.get("reasoning") else {}
        return {"messages": [{"role": "user", "content": content}, {"role": "assistant", "content": top["text"], **reasoning}]}
    if kind == "grpo":
        return {"prompt": content, "answer": top["answer"]} if top.get("answer") is not None else None
    bottom = ranked[-1]
    if len(ranked) < 2 or float(top.get("score", 0)) - float(bottom.get("score", 0)) < margin:
        return None
    return {"prompt": content, "chosen": top["text"], "rejected": bottom["text"]}


def kto_rows(group: list[Row], threshold: float) -> list[Row]:
    """Pure: every judged answer of a prompt as its own row, desirable when its score reaches `threshold`. KTO needs
    no pairs, so the weaker answers a DPO row would drop are kept as undesirable ones; verify's `min_score` still
    rejects the worst before they get here."""
    rows = []
    for answer in best_first(group):
        if answer.get("score") is None:
            continue
        content = f"{answer['context']}\n\n{answer['instruction']}" if answer.get("context") else answer["instruction"]
        rows.append({"prompt": content, "completion": answer["text"], "label": float(answer["score"]) >= threshold,
                     "_sample": answer["sample"]})
    return rows


class SelectStage(Stage[SyntheticConfig]):
    name: ClassVar[str] = "select"
    requires: ClassVar[tuple[str, ...]] = ("verify",)
    sections: ClassVar[tuple[str, ...]] = ("select",)

    def identity(self) -> Any:
        from modeling.modeling_config import keyed_identity
        leak = self.config.select.leak
        return [super().identity(), keyed_identity(leak.against) if leak else None]

    def run(self, workdir: Path, inputs: dict[str, Outputs]) -> Outputs:
        config, settings = self.config, self.config.select
        verified = read_rows(Path(inputs["verify"]["rows"]))
        counts: dict[str, int] = {"verified": len(verified), "exact_duplicate": 0, "near_duplicate": 0, "leaked": 0, "unassembled": 0}
        # duplicates: exact by normalized text, near by shared n-grams with rows kept so far
        self.progress.update(0, None, "removing duplicates")
        seen: set[str] = set()
        kept_grams: list[set[int]] = []
        unique: list[Row] = []
        for row in sorted(verified, key=lambda row: (row["prompt_id"], row["sample"])):
            text = normalized(text_of(row))
            if text in seen:
                counts["exact_duplicate"] += 1
                continue
            seen.add(text)
            if settings.dedup.near is not None:
                grams = set(shingles(text, settings.dedup.ngram))
                # ponytail: every kept row is compared, O(n^2); MinHash with LSH when a run passes ~50k rows
                if grams and any(len(grams & other) / len(grams) >= settings.dedup.near for other in kept_grams):
                    counts["near_duplicate"] += 1
                    continue
                kept_grams.append(grams)
            unique.append(row)
        # leaks: rows that reproduce evaluation items
        if settings.leak is not None:
            self.progress.update(0, None, "removing leaks")
            items = [item for source in settings.leak.against for item in SOURCES.get(source.name)(source.params)]
            index = LeakIndex(items, settings.leak.ngram, settings.leak.threshold)
            clean = []
            for row in unique:
                if index.leaks(text_of(row)):
                    counts["leaked"] += 1
                else:
                    clean.append(row)
            unique = clean
        # assemble one training row per prompt
        self.progress.update(0, None, f"assembling {settings.assemble} rows")
        groups: dict[str, list[Row]] = {}
        for row in unique:
            groups.setdefault(row["prompt_id"], []).append(row)
        rows: list[Row] = []
        for prompt_id in sorted(groups):
            if settings.assemble == "kto":
                answers = kto_rows(groups[prompt_id], settings.kto_threshold)
                counts["unassembled"] += not answers
                rows += [{**answer, "_prompt_id": prompt_id, "_id": key("row", "kto", prompt_id, answer["_sample"])} for answer in answers]
                continue
            made = assemble(settings.assemble, groups[prompt_id], settings.margin, settings.decision, settings.scored)
            if made is None:
                counts["unassembled"] += 1
                continue
            rows.append({**made, "_prompt_id": prompt_id, "_id": key("row", settings.assemble, prompt_id)})
        if settings.max_rows is not None:
            rows = rows[: settings.max_rows]
        counts["rows"] = len(rows)
        write_rows(workdir / ROWS, [{k: v for k, v in row.items() if not k.startswith("_")} for row in rows])
        stages = trail(inputs, self.name, {"counts": counts})
        manifest = {"recipe": config.recipe, "name": config.name, "assemble": settings.assemble, "counts": counts, "stages": stages,
                    "teacher": teacher_from(config.teacher).identity(),
                    "cost_usd": sum(float(summary.get("cost_usd", 0.0)) for summary in stages.values()),
                    "seeds": [seed.model_dump(mode="json") for seed in config.seeds],
                    "settings": {"prompts": config.prompts.model_dump(mode="json"), "evolve": config.evolve.model_dump(mode="json") if config.evolve else None,
                                 "respond": config.respond.model_dump(mode="json"), "verify": config.verify.model_dump(mode="json"),
                                 "select": settings.model_dump(mode="json")}}
        write_json(workdir / MANIFEST, manifest)
        self.progress.update(1, 1)
        return {"rows": str(workdir / ROWS), "manifest": str(workdir / MANIFEST), "count": len(rows), "counts": counts,
                "cost_usd": manifest["cost_usd"], "trail": stages}
