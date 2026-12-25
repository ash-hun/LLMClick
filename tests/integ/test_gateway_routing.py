"""`gateway_routing` end to end with a fake teacher and a tiny model: two-question decision rows written and
labelled by different teachers, the readout model trained on them, and the human-set report per question and label."""

import json
from typing import Any
from pathlib import Path

import pytest

from data.teacher_client import TEACHERS, Completion, Teacher
from tests.recipe_inputs import decision_raw
from core import pipeline_runner

KINDS = ["coding", "summarization", "other"]
LABELS = {"coding": "writes code", "summarization": "shortens a text", "other": "anything else"}
SYSTEM = "Label the request. Reply with a JSON object: {\"task\": ..., \"complexity\": {\"steps\": 0, \"context\": 0}}"


class FakeTeacher(Teacher):
    """Writes `n` requests named after their option (the last one a trap named after another option) and labels a
    request by its first word, with points from its number and its attachment line; one sample of request 0 (the
    config's seed is 3, so one seed in three) scores higher, so that label loses the majority."""
    name = "gateway_fake"
    calls: list[str] = []

    def complete(self, messages: list[dict[str, str]], *, max_tokens: int, temperature: float, seed: int,
                 reasoning: bool = False) -> Completion:
        content = messages[-1]["content"]
        FakeTeacher.calls.append(self.model)
        if messages[0]["role"] == "system":
            request = content.split("\n\n")[-1]
            number = int(request.split("request ")[1].split(" ")[0])
            steps = 2 if number == 0 and seed % 3 == 0 else number % 3
            points = {"steps": steps, "context": 2 * int(content.startswith("Attachments:"))}
            text = json.dumps({"task": request.split(" ")[0], "complexity": points})
        else:
            option = content.split("must clearly be '")[1].split("'")[0]
            count = int(content.split("Write ")[1].split(" ")[0])
            trap = [kind for kind in KINDS if kind != option][0]
            examples = [{"history": [], "request": f"{option if i < count - 1 else trap} request {i} of batch {seed} by {self.model}",
                         "attachments": [{"type": "spreadsheet", "tokens": 100 + i}] if i % 2 else []} for i in range(count)]
            text = json.dumps(examples)
        return Completion(text, len(content.split()), len(text.split()), 0.0)


@pytest.fixture(autouse=True)
def fake_teacher() -> Any:
    if "gateway_fake" not in TEACHERS:
        TEACHERS.register("gateway_fake")(FakeTeacher)
    FakeTeacher.calls = []
    yield


def data_config(out: Path, writer: str = "writer", labeller: str = "labeller") -> dict[str, Any]:
    return {
        "pipeline": {"recipe": "data_synthetic", "name": "gateway", "seed": 3, "output_dir": str(out)},
        "teacher": {"name": "gateway_fake", "model": writer},
        "seeds": [{"kind": kind, "values": [f"a {kind} situation"]} for kind in KINDS],
        "prompts": {"generator": "labelled_requests", "per_seed": 2,
                    "params": {"n": 4, "languages": ["Korean"], "history": [0], "attachments": ["spreadsheet"], "labels": LABELS}},
        "respond": {"teacher": {"name": "gateway_fake", "model": labeller}, "answers_per_question": 3, "max_tokens": 64, "system": SYSTEM},
        "verify": {"schema_recipe": "llm_decision_sft", "reward": {"name": "exact_match"}, "majority": "exact"},
        "select": {"assemble": "decision", "dedup": {"near": None},
                   "decision": {"name": "task", "instructions": "Which task?", "criteria": LABELS},
                   "scored": {"name": "complexity", "instructions": "How complex?", "criteria": {"low": "L", "medium": "M", "high": "H"},
                              "signals": {"steps": "0 1 2", "context": "0 1 2"}, "thresholds": [2, 3]}},
    }


def test_rows_carry_both_questions_labelled_by_the_other_teacher(tmp_path: Path) -> None:
    stages = pipeline_runner.build(data_config(tmp_path)).run()["stages"]
    assert stages["prompts"]["count"] == 24 and set(FakeTeacher.calls) == {"writer", "labeller"}
    assert stages["verify"]["reasons"] == {"reward": 18, "majority": 6}  # 6 traps x 3 labels; request 0 of each call, once
    rows = [json.loads(line) for line in Path(stages["select"]["rows"]).read_text().splitlines()]
    assert len(rows) == 18 and all(set(row["questions"]) == {"task", "complexity"} for row in rows)
    for row in rows:
        task, complexity = row["questions"]["task"], row["questions"]["complexity"]
        assert task["criteria"] == LABELS and row["state"].split("\n\n")[-1].startswith(task["label"])
        assert complexity["criteria"] == {"low": "L", "medium": "M", "high": "H"} and complexity["label"] in complexity["criteria"]
    attached = [row for row in rows if row["state"].startswith("Attachments: spreadsheet (")]
    assert len(attached) == 6 and {row["questions"]["complexity"]["label"] for row in rows} == {"low", "medium", "high"}
    assert all("Attachments" not in row["state"] for row in rows if row not in attached)

    other = pipeline_runner.build(data_config(tmp_path, labeller="another"))
    same = pipeline_runner.build(data_config(tmp_path))
    assert other.fingerprint("prompts") == same.fingerprint("prompts") and other.fingerprint("respond") != same.fingerprint("respond")
    with pytest.raises(ValueError, match="needs select.decision"):
        config = data_config(tmp_path)
        del config["select"]["decision"]
        pipeline_runner.build({**config, "select": {**config["select"], "assemble": "sft"}, "verify": {}})


def test_the_model_trains_on_the_rows_and_the_report_breaks_down_questions_and_labels(tiny_model: Path, tmp_path: Path) -> None:
    rows = pipeline_runner.build(data_config(tmp_path / "data")).run()["stages"]["select"]["rows"]
    config = decision_raw("llm_decision_sft", tiny_model, tmp_path / "model", "readout", {"think_fraction": 0})
    config["data"]["sources"] = [{"name": "local_jsonl", "path": rows}]
    config["validation"] = {"min": {"accuracy/task": 0.0}}
    trained = pipeline_runner.build(config).run()
    metrics = trained["stages"]["validate"]["metrics"]
    assert {"accuracy", "accuracy/task", "accuracy/complexity", "ece"} <= set(metrics) and trained["stages"]["validate"]["passed"]

    evaluation = {"pipeline": {"recipe": "evaluation_decision", "name": "human", "output_dir": str(tmp_path / "eval"), "device": "cpu"},
                  "model": {"experiment": trained["directory"], "checkpoint": "validate"},
                  "data": {"sources": [{"name": "local_jsonl", "path": trained["stages"]["data"]["validation"]}]},
                  "think": "off", "evaluation": {"batch_size": 1}}
    report = json.loads(Path(pipeline_runner.build(evaluation).run()["stages"]["report"]["report"]).read_text())
    scores = report["scores"]["nothink"]
    assert set(scores["by_question"]) == {"task", "complexity"} and scores["by_question"]["task"]["accuracy"] == metrics["accuracy/task"]
    assert set(scores["by_question"]["task"]["by_label"]) <= set(KINDS) and scores["by_question"]["task"]["chance"] == pytest.approx(1 / 3)
    items = [json.loads(line) for line in Path(report["items"]).read_text().splitlines()]
    assert all(item["option"] in {**LABELS, "low": "", "medium": "", "high": ""} and "predicted_option" in item for item in items)

    given = [json.loads(line) for line in Path(rows).read_text().splitlines()]
    held_out = tmp_path / "held_out.jsonl"
    held_out.write_text("".join(json.dumps({"id": str(i), **row}, ensure_ascii=False) + "\n" for i, row in enumerate(given[:3])))
    config["data"]["sources"][0]["exclude"] = str(held_out)
    without = pipeline_runner.build(config).run()
    kept = [json.loads(line)["state"] for split in ("train", "validation") for line in Path(without["stages"]["data"][split]).read_text().splitlines()]
    assert without["directory"] != trained["directory"] and sorted(kept) == sorted(row["state"] for row in given[3:])
    comparison = {"pipeline": {"recipe": "evaluation_compare", "name": "candidates", "output_dir": str(tmp_path / "eval"), "device": "cpu"},
                  "runs": [{"label": "untrained", "experiment": without["directory"], "checkpoint": "base"},
                           {"label": "final", "experiment": without["directory"], "checkpoint": "validate"}],
                  "decision": {"data": {"sources": [{"name": "local_jsonl", "path": str(held_out)}]}, "think": "off"},
                  "evaluation": {"batch_size": 1}}
    result = pipeline_runner.build(comparison).run()["stages"]["report"]
    report = json.loads(Path(result["report"]).read_text())
    assert set(report["decision_pairs"]["nothink"]["final - untrained"]) == {"task", "complexity"}
    assert set(report["decision_mistakes"]["nothink"]) == {"untrained", "final"}
    assert "## Paired accuracy differences (nothink)" in Path(result["summary"]).read_text()


def test_the_shipped_configs_validate() -> None:
    for name in ("data/gateway_routing_claude", "data/gateway_routing_gpt", "llm/gateway_routing", "llm/gateway_routing_small",
                 "evaluation/gateway_routing", "evaluation/gateway_routing_compare"):
        built = pipeline_runner.load(f"configs/{name}.yaml")
        assert built.plan()
    claude, gpt = (pipeline_runner.load(f"configs/data/gateway_routing_{half}.yaml").config for half in ("claude", "gpt"))
    assert claude.teacher.name == gpt.respond.teacher.name == "claude_cli" and gpt.teacher.name == claude.respond.teacher.name == "codex_cli"
    assert claude.select.scored is not None and claude.select.scored.label({"steps": 1, "knowledge": 0, "context": 1, "constraints": 1, "output": 0}) == "medium"
