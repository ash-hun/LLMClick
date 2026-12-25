"""Fixtures that need no download or GPU: no network, a tiny random LM, and the fakes and runs several files share."""

import sys
import json
import socket
from typing import Any
from pathlib import Path

import pytest

from tests.speech_fakes import FakeEmbedder, FakeListener, FakePiper, FakeRater, FakeSpeaker, fake_feature_models
from modeling.llm.models.transformer_backbone import TransformerBackbone
from modeling.llm.models.backbone_config import LLMBackboneConfig
from tests.recipe_fakes import FakeHarness, FakeWandb
from tests.recipe_inputs import TEXTS, raw
from core import pipeline_runner

CHATML = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
TRANSCRIPTION = ("{% for m in messages %}{% for c in m['content'] if c['type'] == 'text' %}<|{{ c['transcript_mode'] }}|>"
                 "<|{{ c['language'] or 'unklang' }}|>{% endfor %}{% endfor %}")
LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost"}
# the tiny model's vocabulary comes from these files only: a sample added for a new recipe must not reshuffle the
# token ids, and with them the random weights every other test was tuned on
CORPUS = ("embedding_contrastive", "llm_decision", "llm_dpo", "llm_grpo", "llm_instruction", "llm_sft")


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test that reaches a real API is slow, costs money and follows the other side's state: external calls fail."""
    connect = socket.socket.connect

    def guarded(self: socket.socket, address: Any) -> None:
        if self.family in (socket.AF_INET, socket.AF_INET6) and address[0] not in LOCAL_HOSTS:
            raise RuntimeError(f"a test tried to reach {address[0]}: mock the client instead")
        connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded)


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 2-layer GPT-2 with random weights and a word-level tokenizer over the sample rows, saved like a Hub model."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    import torch

    special = ["<unk>", "<pad>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|fim_prefix|>", "<|fim_middle|>",
               "<|fim_suffix|>", "<|box_start|>", "<|box_end|>"]
    tokenizer = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    corpus = [Path(f"samples/{name}.jsonl").read_text() for name in CORPUS]
    corpus += ["system user assistant Context Question Options no yes A B C D E F"]
    tokenizer.train_from_iterator(corpus, trainers.WordLevelTrainer(special_tokens=special))
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>", pad_token="<pad>",
                                   eos_token="<|im_end|>", chat_template=CHATML)
    torch.manual_seed(0)
    # no dropout, like the Qwen models: training-mode and evaluation-mode outputs agree, so tests can compare them
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(fast), n_positions=256, n_embd=32, n_layer=2, n_head=2,
                                       resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
                                       bos_token_id=fast.eos_token_id, eos_token_id=fast.eos_token_id))
    path = tmp_path_factory.mktemp("tiny-model")
    model.save_pretrained(path)
    fast.save_pretrained(path)
    return path


@pytest.fixture(scope="session")
def bpe_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 2-layer GPT-2 with a byte-level BPE tokenizer (the kind `model.tokenizer.tokens` extends) over a few Korean
    sample rows, so most Korean words split into several tokens."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    import torch

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    texts = [json.loads(line)["text"] for line in Path("samples/llm_pretrain_ko.jsonl").read_text(encoding="utf-8").splitlines()[:10]]
    tokenizer.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=400, special_tokens=["<|im_start|>", "<|im_end|>", "<think>", "</think>"],
                                                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="<|im_end|>", pad_token="<|im_end|>", chat_template=CHATML)
    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(fast), n_positions=256, n_embd=32, n_layer=2, n_head=2, resid_pdrop=0.0,
                                       embd_pdrop=0.0, attn_pdrop=0.0, bos_token_id=fast.eos_token_id, eos_token_id=fast.eos_token_id))
    path = tmp_path_factory.mktemp("bpe-model")
    model.save_pretrained(path)
    fast.save_pretrained(path)
    return path


@pytest.fixture(scope="session")
def tiny_transcriber(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A Cohere Transcribe 2 of two small layers with random weights and a word-level tokenizer over the recorded
    texts, saved like the Hub model."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import (CohereAsrFeatureExtractor, CohereAsrV2Config, CohereAsrV2ForConditionalGeneration, CohereAsrV2Processor,
                              PreTrainedTokenizerFast)
    import torch

    special = ["<unk>", "\u2581", "<pad>", "<|endoftext|>", "<|verbatim|>", "<|clean|>", "<|unklang|>", "<|en|>", "<|ko|>"]
    tokenizer = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.train_from_iterator(TEXTS, trainers.WordLevelTrainer(special_tokens=special))
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>", pad_token="<pad>", eos_token="<|endoftext|>",
                                   additional_special_tokens=special[4:])
    start, pad, end = fast.convert_tokens_to_ids(["\u2581", "<pad>", "<|endoftext|>"])
    tokens = {"pad_token_id": pad, "eos_token_id": end, "bos_token_id": start}
    torch.manual_seed(0)
    model = CohereAsrV2ForConditionalGeneration(CohereAsrV2Config(
        encoder_config={"hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 64,
                        "subsampling_conv_channels": 8},
        decoder_config={"vocab_size": len(fast), "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2,
                        "num_key_value_heads": 1, "head_dim": 16, "intermediate_size": 64, **tokens},
        alignment_head_config={"vocab_size": 8, "word_timestamp_layer": 0, "word_boundary_layer": 1, "hidden_size": 8},
        vocab_size=len(fast), decoder_start_token_id=start, **tokens))
    path = tmp_path_factory.mktemp("tiny-transcriber")
    model.save_pretrained(path)
    CohereAsrV2Processor(CohereAsrFeatureExtractor(), fast, fast, chat_template=TRANSCRIPTION).save_pretrained(path)
    return path


@pytest.fixture(scope="module")
def trained(tiny_model: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """A tiny `llm_sft` experiment the evaluation recipes score, trained once per test file."""
    out = tmp_path_factory.mktemp("trained")
    result = pipeline_runner.build(raw("llm_sft", tiny_model, out)).run()
    return result


@pytest.fixture
def backbone(tiny_model: Path) -> TransformerBackbone:
    """The tiny model loaded as a transformer backbone on the CPU."""
    loaded = TransformerBackbone(LLMBackboneConfig(architecture="transformer", name=str(tiny_model)))
    loaded.load("cpu")
    return loaded


@pytest.fixture
def wandb(monkeypatch: pytest.MonkeyPatch) -> FakeWandb:
    fake = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    return fake


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeHarness:
    """lm_eval's `simple_evaluate` replaced by a FakeHarness."""
    import lm_eval

    harness = FakeHarness()
    monkeypatch.setattr(lm_eval, "simple_evaluate", harness.simple_evaluate)
    return harness


@pytest.fixture
def piper(monkeypatch: pytest.MonkeyPatch) -> FakePiper:
    """The Piper program, Whisper and the quality and speaker raters of the tts recipes replaced by fakes;
    `data_speech` patches other places and keeps its own `piper` fixture."""
    fake = FakePiper()
    for name in ("speak", "fit", "export"):
        monkeypatch.setattr(f"modeling.tts.piper_process.{name}", getattr(fake, name))
    monkeypatch.setattr("modeling.tts.piper_process.version", lambda: "test")
    monkeypatch.setattr("modeling.tts.tts_stages.Listener", FakeListener(fake, heard_as="a recording"))
    monkeypatch.setattr("modeling.tts.tts_stages.Rater", lambda directory: FakeRater(fake))
    monkeypatch.setattr("modeling.tts.tts_stages.Speaker", lambda recordings: FakeSpeaker(fake))
    return fake


@pytest.fixture
def wakeword_front_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """openWakeWord's feature models replaced by FakeEmbedder; the wakeword files use it on every test."""
    monkeypatch.setattr("modeling.wakeword.feature_embedder.ensure", fake_feature_models)
    monkeypatch.setattr("modeling.wakeword.feature_embedder.Embedder", FakeEmbedder)
