"""The labelled questions the retrieval evaluation asks (``eval/questions.yaml``)."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.constants import EvaluationMessages


class EvaluationLabel(BaseModel):
    """A chunk that answers: its file and a phrase copied from its text."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    file: str = Field(min_length=1)
    contains: str = Field(min_length=3)


class EvaluationQuestion(BaseModel):
    """One question and every chunk that answers it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    question: str = Field(min_length=3)
    #: Empty when no document answers it; such questions are scored apart.
    relevant: list[EvaluationLabel] = []
    #: Used by the answer evaluation (step 5.9), not here.
    expected_answer: str | None = None


class EvaluationQuestionSet(BaseModel):
    """The whole question file."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    questions: list[EvaluationQuestion] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        ids = [question.id for question in self.questions]
        repeated = sorted({i for i in ids if ids.count(i) > 1})
        if repeated:
            raise ValueError(
                EvaluationMessages.DUPLICATE_IDS.format(ids=", ".join(repeated))
            )
        return self
