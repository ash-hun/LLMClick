"""Row source `decision_requests`: requests labelled by hand, as the decision rows a `data_synthetic` config assembles."""

from pathlib import Path
from typing import Any

import yaml

from core.file_store import read_jsonl
from data.data_config import SyntheticConfig
from data.prompts_stage import attachment_block
from data.select_stage import decision_row
from modeling.tuning.row_sources import SOURCES, Row


def synthetic_settings(path: str) -> SyntheticConfig:
    """The `data_synthetic` config at `path`, validated; its `select.decision` and `select.scored` are the questions."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    settings = SyntheticConfig(**{**raw.get("pipeline", {}), **{key: value for key, value in raw.items() if key != "pipeline"}})
    if settings.recipe != "data_synthetic" or settings.select.decision is None:
        raise ValueError(f"{path} is not a data_synthetic config with select.decision")
    return settings


@SOURCES.register("decision_requests")
def decision_requests(params: dict[str, Any]) -> list[Row]:
    """params: path (rows {"instruction", "attachments"?: [{"type", "tokens", "content"?}], "id"?, and one key per question
    name holding its label), config (the data_synthetic config whose questions, criteria and attachment kinds the rows
    take, so an evaluation set reads exactly as the training rows do), limit?."""
    settings = synthetic_settings(str(params["config"]))
    decision, scored = settings.select.decision, settings.select.scored
    assert decision is not None  # synthetic_settings checked
    kinds = [str(kind) for kind in settings.prompts.params.get("attachments") or []]
    chars = int(settings.prompts.params.get("attachment_chars", 0))
    rows: list[Row] = []
    for index, given in enumerate(read_jsonl(Path(params["path"]))[: params.get("limit")]):
        try:
            prompt: Row = {"instruction": str(given["instruction"]).strip(), "answer": given.get(decision.name)}
            if scored is not None:
                prompt["labels"] = {scored.name: given.get(scored.name)}
            block = attachment_block(given.get("attachments") or [], kinds, chars)
            if block:
                prompt["context"] = block
            made = decision_row(prompt, decision, scored)
        except (KeyError, ValueError) as error:
            raise ValueError(f"row {index} of {params['path']}: {error}") from None
        rows.append({**({"id": given["id"]} if "id" in given else {}), **made})
    return rows
