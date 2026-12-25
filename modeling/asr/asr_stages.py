"""The data stage of the speech recognition recipes: rows whose recordings are found on disk."""

from typing import Any

from modeling.tuning.training_method import Row
from modeling.tuning.tuning_stages import DataStage
from modeling.modeling_config import Keyed
from modeling.tts import audio_file


class RecordingsStage(DataStage):
    """The tuning family's data stage with every `audio` made absolute, from `audio_dir` or the source file's directory."""

    def identity(self) -> Any:
        return [super().identity(), audio_file.signatures(self.config.data.sources)]

    def read(self, source: Keyed) -> list[Row]:
        # a file that is not found keeps the path the row gave, which the method's check then names
        return [{**row, "audio": str(path or row.get("audio"))} for _, row, path in audio_file.recordings(source)]
