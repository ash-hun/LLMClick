"""Stage `prompts`: instructions from seeds, through a generator; answers come later, in `respond`."""

import re
import json
from pathlib import Path
from typing import Any, ClassVar

from core.recipe_registry import Registry
from core.stage_base import Outputs, Stage
from data.data_config import SeedConfig
from data.row_store import Row, cached, keep, key, read_rows, trail, write_rows
from data.teacher_client import Teacher, teacher_from

GENERATORS = Registry("generator")  # (teacher or None, seed row, index, settings, call) -> prompt rows
PROMPTS = "prompts.jsonl"
NUMBERED = re.compile(r"^\s*(?:\d+[.)]|[-*])\s*(.+?)\s*$")
ATTACHMENTS = "Attachments: "


def lines_of(text: str) -> list[str]:
    """Numbered or bulleted lines of a teacher's answer, without the markers."""
    found = []
    for line in text.split("\n"):
        match = NUMBERED.match(line)
        if match and match.group(1):
            found.append(match.group(1))
    return found


@GENERATORS.register("passthrough")
def passthrough(teacher: Teacher | None, seed: Row, index: int, params: dict[str, Any], ask: Any) -> list[Row]:
    """The seed text is already the instruction; `answer_field` names a column with the reference answer."""
    row = seed.get("row") or {}
    answer = row.get(params.get("answer_field", "answer")) if params.get("answer_field") else row.get("answer")
    return [{"instruction": seed["text"], **({"answer": str(answer)} if answer is not None else {})}]


@GENERATORS.register("topic_questions")
def topic_questions(teacher: Teacher | None, seed: Row, index: int, params: dict[str, Any], ask: Any) -> list[Row]:
    """Nemotron's open Q&A prompt: `n` questions about a topic, then each made more specific."""
    count = int(params.get("n", 3))
    language = params.get("language", "English")
    first = ask([{"role": "user", "content": f"Can you generate {count} questions or requests related to {seed['text']}? "
                                             f"Write them in {language}, one per line, numbered. Only the questions."}])
    questions = lines_of(first)[:count] or [first.strip()]
    rows = []
    for question in questions:
        refined = ask([{"role": "user", "content": f"Rewrite this question to be more detailed and specific, in {language}. "
                                                   f"Reply with the rewritten question only.\n\n{question}"}]).strip()
        rows.append({"instruction": refined or question})
    return rows


@GENERATORS.register("persona_task")
def persona_task(teacher: Teacher | None, seed: Row, index: int, params: dict[str, Any], ask: Any) -> list[Row]:
    """Tulu 3's persona-driven prompt: one realistic request this persona would make, about one skill."""
    skills = params.get("skills") or ["a question or task from their daily work"]
    skill = skills[(index + sum(ord(c) for c in seed["id"])) % len(skills)]
    language = params.get("language", "English")
    text = ask([{"role": "user", "content": f"Persona: {seed['text']}\n\nWrite one realistic request this person would make to an "
                                            f"AI assistant, about {skill}. Write it in {language}, in the first person, as they "
                                            f"would type it. Reply with the request only."}]).strip()
    return [{"instruction": text}] if text else []


@GENERATORS.register("document_qa")
def document_qa(teacher: Teacher | None, seed: Row, index: int, params: dict[str, Any], ask: Any) -> list[Row]:
    """A question answerable from the passage, with its answer, for grounded rows; the passage becomes `context`."""
    language = params.get("language", "English")
    text = ask([{"role": "user", "content": f"Passage:\n{seed['text']}\n\nWrite one question that the passage answers and its "
                                            f"answer, in {language}. Format exactly:\nQ: <question>\nA: <answer>"}])
    question = re.search(r"Q:\s*(.+)", text)
    answer = re.search(r"A:\s*(.+)", text, re.DOTALL)
    if not question or not answer:
        return []
    return [{"instruction": question.group(1).strip(), "answer": answer.group(1).strip(), "context": seed["text"]}]


@GENERATORS.register("utterances")
def utterances(teacher: Teacher | None, seed: Row, index: int, params: dict[str, Any], ask: Any) -> list[Row]:
    """Lines to be read aloud for a speech dataset: `n` things a `speaker` would say about the seed, short enough for
    one recording each, with numbers written as words so the text says what the voice says. A `line` seed is
    already such a line (the agent's name, a fixed reply) and is read as it is."""
    if seed["kind"] == "line":
        return [{"instruction": seed["text"]}]
    count, language = int(params.get("n", 5)), params.get("language", "English")
    speaker = params.get("speaker", "a voice assistant")
    text = ask([{"role": "user", "content": f"Write {count} different things {speaker} would say about {seed['text']}. "
                                            f"Each is one or two sentences of 4 to 30 words, in {language}, with numbers and "
                                            "symbols written out as words. One per line, numbered. Only the lines."}])
    return [{"instruction": line.strip(' "')} for line in lines_of(text)[:count]]


def conversation(history: list[dict[str, str]]) -> str:
    """Pure: earlier turns as the transcript a decision row's state starts with, "User: ..." and "Assistant: ..."."""
    return "\n".join(f"User: {turn['user']}\nAssistant: {turn['assistant']}" for turn in history)


def attachment_line(attachments: list[Any], kinds: list[str]) -> str:
    """Pure: a request's attachments as the line its state carries, "Attachments: spreadsheet (4200 tokens)": the kind
    and the size only, never the content. An entry of another kind or without a positive size is dropped; "" when
    none is left."""
    parts = []
    for entry in attachments:
        size = entry.get("tokens") if isinstance(entry, dict) else None
        if isinstance(entry, dict) and entry.get("type") in kinds and isinstance(size, (int, float)) and not isinstance(size, bool) and size > 0:
            parts.append(f"{entry['type']} ({int(size)} tokens)")
    return ATTACHMENTS + ", ".join(parts) if parts else ""


def json_array(text: str) -> list[Any]:
    """The JSON array in a teacher's answer, code fences and words around it ignored; [] when there is none."""
    start, end = text.find("["), text.rfind("]")
    try:
        found = json.loads(text[start:end + 1]) if 0 <= start < end else []
    except json.JSONDecodeError:
        return []
    return found if isinstance(found, list) else []


@GENERATORS.register("labelled_requests")
def labelled_requests(teacher: Teacher | None, seed: Row, index: int, params: dict[str, Any], ask: Any) -> list[Row]:
    """Requests that belong to one option of a decision, for decision rows: the seed's `kind` is the option and its
    text the situation; `labels` (option -> meaning) shows the teacher every option, so the requests fit theirs and
    not the others'. Each prompt carries its option as `answer` and the turns before it as `context`, so the option
    can depend on the conversation. `languages` and `history` (turns before the request, e.g. [0, 1, 2]) turn by
    index: `per_seed` prompts cover every combination in turn. With `attachments` (the kinds of file a request may
    refer to), the teacher attaches one to some requests, and its kind and size open the `context`."""
    labels: dict[str, str] = params.get("labels") or {}
    kinds = [str(kind) for kind in params.get("attachments") or []]
    if seed["kind"] not in labels:
        raise ValueError(f"seed kind {seed['kind']!r} is not one of prompts.params.labels {list(labels)}")
    languages = params.get("languages") or [params.get("language", "English")]
    lengths = [int(turns) for turns in params.get("history") or [0]]
    language, turns = languages[index % len(languages)], lengths[(index // len(languages)) % len(lengths)]
    count = int(params.get("n", 5))
    options = "\n".join(f"- {label}: {meaning}" for label, meaning in labels.items())
    before = (f"Each example has the {turns} exchange(s) right before the request (what the user said and what the "
              "assistant replied), and the request continues that conversation. " if turns else "")
    attached = (f'Some requests refer to a file the user attaches: give it as "attachments", one entry per file with its '
                f'"type" (one of {", ".join(kinds)}) and "tokens" (its length in tokens), and leave "attachments" empty for '
                f'the others. ' if kinds else "")
    shape = ('[{"history": [{"user": "...", "assistant": "..."}], "request": "..."'
             + (', "attachments": [{"type": "...", "tokens": 1234}]' if kinds else "") + "}]")
    text = ask([{"role": "user", "content": f"An assistant decides, for every request it gets, which of these applies:\n{options}\n\n"
                                            f"Write {count} different examples of a request a user would say or type to the "
                                            f"assistant in this situation: {seed['text']}. {before}{attached}Each request must "
                                            f"clearly be '{seed['kind']}' and none of the other options. Vary the length, wording "
                                            f"and register, as people really talk to an assistant. Write them in {language}. Reply "
                                            f"with a JSON array only, {shape}, with exactly {turns} item(s) in every history."}])
    rows = []
    for example in json_array(text)[:count]:
        if not isinstance(example, dict) or not str(example.get("request") or "").strip():
            continue
        history = [turn for turn in example.get("history") or [] if isinstance(turn, dict) and turn.get("user") and turn.get("assistant")]
        attachments: list[Any] = example["attachments"] if isinstance(example.get("attachments"), list) else []
        parts = [conversation(history[-turns:]) if turns else "", attachment_line(attachments, kinds) if kinds else ""]
        context = "\n\n".join(part for part in parts if part)
        rows.append({"instruction": str(example["request"]).strip(), "answer": seed["kind"], "language": language,
                     "turns": turns, **({"context": context} if context else {})})
    return rows


class Calls:
    """The teacher calls one generator job makes, with their cost; one per job, so the cache entry holds the bill."""

    def __init__(self, teacher: Teacher | None, max_tokens: int, temperature: float, seed: int) -> None:
        self.teacher, self.max_tokens, self.temperature, self.seed = teacher, max_tokens, temperature, seed
        self.cost = {"input": 0, "output": 0, "usd": 0.0, "calls": 0}

    def __call__(self, messages: list[dict[str, str]]) -> str:
        if self.teacher is None:
            raise ValueError("this generator asks a model: set `teacher` in the config")
        completion = self.teacher.complete(messages, max_tokens=self.max_tokens, temperature=self.temperature, seed=self.seed)
        self.cost["input"] += completion.input_tokens
        self.cost["output"] += completion.output_tokens
        self.cost["usd"] += completion.cost_usd
        self.cost["calls"] += 1
        return completion.text


class PromptsStage(Stage[SeedConfig]):
    """Per seed and index, a generator call cached under the prompt's natural key, so a rerun after a crash makes
    only the prompts that are missing and the same ones again."""
    name: ClassVar[str] = "prompts"
    requires: ClassVar[tuple[str, ...]] = ("seeds",)
    sections: ClassVar[tuple[str, ...]] = ("prompts", "seed")

    def identity(self) -> Any:
        return [super().identity(), teacher_from(self.config.teacher).identity() if self.config.teacher else None]

    def run(self, workdir: Path, inputs: dict[str, Outputs]) -> Outputs:
        config, settings = self.config, self.config.prompts
        teacher = teacher_from(config.teacher) if config.teacher else None
        generator = GENERATORS.get(settings.generator)
        seeds = read_rows(Path(inputs["seeds"]["rows"]))
        rows: list[Row] = []
        calls = empty = 0
        jobs = [(seed, index) for seed in seeds for index in range(settings.per_seed)]
        for done, (seed, index) in enumerate(jobs):
            self.progress.update(done, len(jobs), settings.generator)
            identifier = key("prompt", seed["id"], settings.generator, index, settings.params)
            entry = cached(workdir / "cache", identifier)
            if entry is None:
                ask = Calls(teacher, settings.max_tokens, settings.temperature, config.seed + done)
                made = generator(teacher, seed, index, settings.params, ask)
                entry = keep(workdir / "cache", identifier, {"made": made, "cost": ask.cost})
                calls += 1
            for position, made_row in enumerate(entry["made"]):
                instruction = str(made_row["instruction"]).strip()
                if not instruction:
                    empty += 1  # a generator that got nothing usable back; the cache keeps the attempt
                    continue
                if settings.constraints:
                    instruction += " " + settings.constraints[sum(ord(c) for c in identifier) % len(settings.constraints)]
                rows.append({**made_row, "id": key("prompt", identifier, position), "seed_id": seed["id"], "instruction": instruction})
        self.progress.update(len(jobs), len(jobs))
        rows.sort(key=lambda row: row["id"])
        write_rows(workdir / PROMPTS, rows)
        if not rows:
            raise ValueError(f"the generator produced no usable prompts from {len(seeds)} seeds ({empty} empty); check the teacher's answers in cache/")
        summary = {"count": len(rows), "seeds": len(seeds), "generated_now": calls, "empty": empty, **spend(workdir)}
        return {"rows": str(workdir / PROMPTS), **summary, "trail": trail(inputs, self.name, summary)}


def spend(workdir: Path) -> dict[str, Any]:
    """Tokens and cost of every cached call in a stage directory, built or reused: the ledger is the cache itself."""
    total = {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "calls": 0}
    for path in sorted((workdir / "cache").glob("*.json")) if (workdir / "cache").is_dir() else []:
        entry = cached(workdir / "cache", path.stem) or {}
        cost = entry.get("cost") or {}
        total["input_tokens"] += int(cost.get("input", 0))
        total["output_tokens"] += int(cost.get("output", 0))
        total["cost_usd"] += float(cost.get("usd", 0.0))
        total["calls"] += int(cost.get("calls", 0))
    return total
