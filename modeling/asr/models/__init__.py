"""Speech recognition model catalog: `model.architecture` in the YAML resolves here."""

from core.recipe_registry import Registry

ASR_BACKBONES = Registry("speech recognition architecture")

from modeling.asr.models import cohere_backbone  # noqa: E402, F401
