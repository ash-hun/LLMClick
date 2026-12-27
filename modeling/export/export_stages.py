"""Stages of `llm_decision_export`: the `train` stage moves the head instead of training, validation compares the answers."""

import shutil
from pathlib import Path
from typing import ClassVar

from modeling.llm.models.llm_backbone import HEAD_CONFIG, LLMBackbone
from core.file_store import read_json, read_jsonl, staged_directory, write_json
from modeling.llm.methods.decision.decision_method import DecisionMethod
from modeling.export.head_merge import output_layer, write_exported
from modeling.tuning.tuning_stages import MeasureStage, TuneStage
from modeling.tuning.training_loop import CHECKPOINT, SUMMARY
from modeling.llm.models.heads.readout_head import ReadoutHead
from modeling.export.export_config import ExportConfig
from modeling.tuning.training_method import fitting
from core.device_selector import resolve_device
from core.stage_base import Outputs


class ExportStage(TuneStage):
    """Measure the trained model on the held-out rows, then write it with the head in its output layer. Named `train`
    so validation, evaluation recipes and `checkpoint: validate` read it like any trained model."""
    sections: ClassVar[tuple[str, ...]] = ("seed", "recipe", "model", "training", "method", "device")

    def train(self, workdir: Path, inputs: dict[str, Outputs]) -> Outputs:
        config = self.config
        assert isinstance(config, ExportConfig)
        checkpoint, summary = workdir / CHECKPOINT, workdir / SUMMARY
        if not (summary.exists() and checkpoint.is_dir()):
            shutil.rmtree(checkpoint, ignore_errors=True)  # a crash between writing the model and the summary
            backbone, method = config.build_backbone(), config.build_method()
            assert isinstance(backbone, LLMBackbone) and isinstance(method, DecisionMethod)
            source = Path(backbone.origin(None)[0])
            if not (source / HEAD_CONFIG).is_file():  # loading would start a fresh head, and export untrained answers
                raise ValueError(f"{source} holds no trained decision head ({HEAD_CONFIG}); point model.init at the "
                                 "checkpoint directory a decision recipe wrote")
            self.progress.update(0, None, "loading decision model")
            with backbone.loaded(resolve_device(config.device)):
                held_out = fitting(backbone, method, read_jsonl(Path(inputs["data"]["validation"])), config.training,
                                   self.progress, "validation")
                base = method.evaluate(backbone, held_out, config.validation.batch_size, self.progress)
                head = backbone.head
                assert isinstance(head, ReadoutHead)
                layer = output_layer(head.linear.weight.detach().cpu(), head.temperature,
                                     [backbone.token_ids(code)[0] for code in head.codes],
                                     backbone.model.get_output_embeddings().weight.shape[0])
            self.progress.update(0, None, "writing the exported model")
            with staged_directory(checkpoint) as staging:
                write_exported(source, staging, layer)
            write_json(summary, {"base_accuracy": base["accuracy"], "base_nll": base["nll"],
                                 "base_temperature": base["temperature"]})
        return {"checkpoint": str(checkpoint), "run": str(workdir), **read_json(summary)}


class ExportMeasureStage(MeasureStage):
    """The exported model's answers on the held-out rows, and how far they moved from the trained model's."""

    def measure(self, workdir: Path, inputs: dict[str, Outputs]) -> dict[str, float]:
        metrics, trained = super().measure(workdir, inputs), inputs["train"]
        return {**metrics, "base_accuracy": float(trained["base_accuracy"]), "base_nll": float(trained["base_nll"]),
                "accuracy_delta": metrics["accuracy"] - float(trained["base_accuracy"]),
                "nll_delta": metrics["nll"] - float(trained["base_nll"])}
