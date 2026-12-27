"""Modeling channel: pipelines that turn a config into a trained, validated model. Importing it registers its recipes."""

from modeling import asr, embedding, export, llm, merge, quantize, tts, vocabulary, wakeword  # noqa: F401
