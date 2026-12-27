"""Config of `llm_decision_export`: a decision recipe whose `model` is the trained checkpoint and which trains nothing."""

from typing import ClassVar

from pydantic import Field, model_validator

from modeling.llm.methods.decision.decision_sft_method import DecisionSFT
from modeling.llm.llm_config import DecisionConfig

EXPORTABLE = "readout"


class ExportConfig(DecisionConfig):
    """Rows are decision records: the held-out share measures the model before and after."""
    method_class: ClassVar = DecisionSFT
    method: DecisionSFT.Config = Field(default_factory=DecisionSFT.Config)

    @model_validator(mode="after")
    def _exportable(self) -> "ExportConfig":
        if self.model.head != EXPORTABLE:
            raise ValueError(f"model.head is {self.model.head!r}; only {EXPORTABLE!r} scores options with one row per option "
                             "code, which is what an output layer holds")
        if self.training.adapter is not None:
            raise ValueError("llm_decision_export trains nothing; remove training.adapter")
        if self.method.eval_think or self.method.think_fraction > 0:
            raise ValueError("an exported model cannot reason first: its output layer holds only the option codes; "
                             "remove method.eval_think and method.think_fraction")
        return self
