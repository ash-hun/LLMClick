"""Recipe `llm_decision_export`: data, then moving the head in place of training, then validation against the trained model."""

from typing import ClassVar

from modeling.export.export_stages import ExportMeasureStage, ExportStage
from modeling.export.export_config import EXPORTABLE, ExportConfig
from modeling.tuning.tuning_pipeline import TuningPipeline
from modeling.tuning.tuning_stages import DataStage
from core.pipeline_runner import recipe


@recipe
class ExportPipeline(TuningPipeline):
    kind: ClassVar[str] = "llm_decision_export"
    config_class = ExportConfig
    stage_classes = (DataStage, ExportStage, ExportMeasureStage)

    @classmethod
    def catalogue(cls) -> dict[str, list[str]]:
        return {**super().catalogue(), "head": [EXPORTABLE]}
