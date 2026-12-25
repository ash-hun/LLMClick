"""Cohere Transcribe 2 (2B and Nano): recordings and their texts to a loss, recordings to transcripts."""

from pathlib import Path
from typing import Any

import torch
import numpy as np
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from modeling.tuning.tuning_backbone import Backbone
from modeling.asr.models import ASR_BACKBONES
from core.device_selector import Device
from core.settings import get_settings


@ASR_BACKBONES.register("cohere_transcribe")
class CohereTranscribe(Backbone):
    processor: Any

    def load(self, device: Device, checkpoint: Path | None = None) -> None:
        origin, revision = self.origin(checkpoint)
        token = get_settings().HF_TOKEN or None
        self.processor = AutoProcessor.from_pretrained(origin, revision=revision, token=token)  # type: ignore[no-untyped-call]
        self.tokenizer = self.processor.tokenizer
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(origin, revision=revision, token=token, dtype=self.dtype).to(device)
        # the word timestamp heads get no gradient from a transcript; frozen, they stay out of the optimizer and snapshots
        self.model.alignment_head.requires_grad_(False)
        self.device = device

    def save(self, path: Path) -> None:
        self.exported().save_pretrained(path)
        self.processor.save_pretrained(path)

    def prompts(self, languages: list[str | None], mode: str) -> list[str]:
        """The decoder prompt of each recording; the template needs an audio entry per prompt but does not read it."""
        silence = [np.zeros(1, dtype=np.float32) for _ in languages]
        rendered: list[str] = self.processor.apply_transcription_request(silence, language=languages, transcript_mode=mode,
                                                                         tokenize=False)
        return rendered

    def targets(self, texts: list[str], languages: list[str | None], mode: str) -> list[str]:
        """What the decoder reads and must write: the prompt, the transcript, the end of text."""
        return [prompt + text + self.tokenizer.eos_token for prompt, text in zip(self.prompts(languages, mode), texts, strict=True)]

    def length(self, text: str, language: str | None, mode: str) -> int:
        """Decoder tokens of one row; the processor puts the start token in front of them."""
        return 1 + len(self.tokenizer(self.targets([text], [language], mode)[0], add_special_tokens=False)["input_ids"])

    def inputs(self, recordings: list[np.ndarray], texts: list[str], **keys: Any) -> tuple[dict[str, Any], Any]:
        """The model's tensors on its device, and which recording each row of them belongs to."""
        batch = self.processor(audio=recordings, text=texts, padding=True, **keys)
        chunks = batch.pop("audio_chunk_index")
        return dict(batch.to(self.device, dtype=self.dtype)), chunks

    def loss(self, recordings: list[np.ndarray], texts: list[str], languages: list[str | None], mode: str) -> torch.Tensor:
        # The encoder's batch norms keep the statistics they were trained with: a small padded batch estimates them
        # badly, and they are buffers, which a resume snapshot does not hold.
        for module in self.model.modules():
            if isinstance(module, torch.nn.BatchNorm1d):
                module.eval()
        batch, _ = self.inputs(recordings, self.targets(texts, languages, mode), output_labels=True)
        loss: torch.Tensor = self.model(**batch).loss
        return loss

    @torch.no_grad()
    def transcribe(self, recordings: list[np.ndarray], languages: list[str | None], mode: str, max_length: int) -> list[str]:
        batch, chunks = self.inputs(recordings, self.prompts(languages, mode))
        tokens = self.model.generate(**batch, max_length=max_length)
        texts: list[str] = self.processor.decode(tokens, skip_special_tokens=True, audio_chunk_index=chunks)
        return texts
