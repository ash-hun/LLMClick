"""One config class per speech recognition recipe: the family's catalog plus the method and its `method:` section."""

from typing import ClassVar

from pydantic import Field

from modeling.asr.methods.transcription_method import Transcription
from modeling.tuning.tuning_config import TuningConfig
from modeling.modeling_config import local_paths
from modeling.tts.audio_file import AUDIO_KEYS
from modeling.asr.models import ASR_BACKBONES


class CohereConfig(TuningConfig):
    backbones: ClassVar = ASR_BACKBONES
    method_class: ClassVar = Transcription
    method: Transcription.Config = Field(default_factory=Transcription.Config)

    def paths(self) -> list[str]:
        return [*super().paths(), *local_paths(self.data.sources, AUDIO_KEYS)]
