"""What to record (the plan), what a take is, and what an export holds."""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.config.config_schema import Section

Kind = Literal["word", "near", "conversation", "background"]
Split = Literal["train", "test"]
TAKE_ID = r"^[0-9a-f]{32}$"
LINE = r"^[^\x00-\x1f]+$"
SPOKEN_WORD = re.compile(r"[\w']+")


def words(text: str) -> list[str]:
    """The words the `wakeword` recipe compares texts by."""
    return SPOKEN_WORD.findall(text.lower())


def says(text: str, phrase: str) -> bool:
    """Pure: whether `phrase`'s words occur together in `text`."""
    said, wanted = words(text), words(phrase)
    return any(said[start:start + len(wanted)] == wanted for start in range(len(said) - len(wanted) + 1))


class Goal(Section):
    train: int = Field(ge=0)
    test: int = Field(ge=0)


class PlanWord(Section):
    id: str = Field(pattern=r"^[a-z0-9_]+$", max_length=40, description="Directory name in an export")
    phrase: str = Field(min_length=1, pattern=LINE, description="The `phrase` of the word's `wakeword` config")
    spoken: list[str] = Field(min_length=1, description="How it is said, e.g. in Korean; the config's `aliases`")
    near: list[str] = Field(default_factory=list, description="What sounds like it but must not wake it")


class RecordingPlan(Section):
    words: list[PlanWord] = Field(min_length=1)
    scenes: list[str] = Field(default_factory=lambda: ["quiet"], min_length=1)
    word_takes: Goal = Field(default_factory=lambda: Goal(train=150, test=50))
    near_takes: Goal = Field(default_factory=lambda: Goal(train=50, test=20))
    conversation_minutes: Goal = Field(default_factory=lambda: Goal(train=60, test=60))
    background_minutes: Goal = Field(default_factory=lambda: Goal(train=30, test=10))

    @model_validator(mode="after")
    def _distinct(self) -> "RecordingPlan":
        if len({word.id for word in self.words}) != len(self.words):
            raise ValueError("two words share an id")
        lines = [text for word in self.words for text in (*word.spoken, *word.near)]
        for text in [*lines, *self.scenes]:
            if len(text) > 100 or not words(text) or not re.match(LINE, text):
                raise ValueError(f"not a line to say: {text!r}")
        # hours of recording must not end in the recipe's refusal of a negative that says the phrase
        for word in self.words:
            others = [text for other in self.words for text in (*(other.spoken if other is not word else []), *other.near)]
            for name in (word.phrase, *word.spoken):
                for text in others:
                    if says(text, name):
                        raise ValueError(f"{text!r} says {name!r} and would be a negative of {word.id!r}")
        return self


class TakeRequest(BaseModel):
    """What the page knows about a take; the server adds the day and what it measures."""
    model_config = ConfigDict(extra="forbid")
    kind: Kind = Field(description="The name, what sounds like it, everyday talk, or the place without speech")
    split: Split = Field(description="train or test; one day holds only one of them")
    word: str | None = Field(default=None, max_length=40, description="The plan's word id; not for long recordings")
    text: str = Field(default="", max_length=100, description="The plan's line that was said; not for long recordings")
    scene: str = Field(max_length=100, description="One of the plan's scenes")
    device: str = Field(default="", max_length=200, description="The microphone's label in the browser")
    track_rate: int | None = Field(default=None, ge=1, le=384000, description="Sample rate the browser reports for the microphone")
    echo_cancellation: bool | None = Field(default=None, description="As the browser reports it")
    noise_suppression: bool | None = Field(default=None, description="As the browser reports it")
    auto_gain: bool | None = Field(default=None, description="As the browser reports it")


class Take(TakeRequest):
    id: str = Field(pattern=TAKE_ID)
    day: str = Field(description="Local date it was recorded on")
    sha256: str
    seconds: float
    peak: float
    touches_edge: bool = Field(description="Speech reaches the start or end: the word may be cut off, or the place is loud")


class Progress(BaseModel):
    kind: Kind
    split: Split
    word: str | None
    done: float = Field(description="Takes, or minutes of conversation and background")
    goal: float
    next_text: str = Field(description="What to say next; empty for conversation and background")


class PlanStatus(BaseModel):
    words: list[PlanWord]
    scenes: list[str]
    progress: list[Progress]


class ExportSummary(BaseModel):
    directory: str
    takes: int
    words: list[str]
