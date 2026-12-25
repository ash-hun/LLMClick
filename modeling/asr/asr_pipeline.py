"""The speech recognition recipes."""

from typing import ClassVar

from modeling.tuning.tuning_pipeline import TuningPipeline
from modeling.tuning.tuning_stages import MeasureStage, TuneStage
from modeling.asr.asr_stages import RecordingsStage
from modeling.asr.asr_config import CohereConfig
from core.pipeline_runner import recipe


@recipe
class CoherePipeline(TuningPipeline):
    kind: ClassVar[str] = "asr_cohere"
    config_class = CohereConfig
    stage_classes = (RecordingsStage, TuneStage, MeasureStage)
