"""Pydantic models that define the exact shape every model reply must have.

Field order matters: the model writes fields in order, so evidence and
reasoning come before the decision they support.
"""

import re
from typing import Literal

from pydantic import BaseModel, Field, ValidationInfo, field_validator

YES_NO = {"yes", "no", "true", "false"}


def normalize(text: str) -> str:
    """Lowercase and collapse whitespace so quotes can be compared fairly."""
    return re.sub(r"\s+", " ", text).strip().lower()


class GroundedAnswer(BaseModel):
    """An answer that must quote the sentence from the notes it is based on."""

    evidence: str = Field(min_length=1, description="One sentence copied word for word from the notes, or 'none'.")
    found_in_notes: bool
    answer: str = Field(min_length=3)
    source: str

    @field_validator("evidence")
    @classmethod
    def evidence_must_be_in_notes(cls, v: str, info: ValidationInfo) -> str:
        if normalize(v) == "none":
            return v
        if len(normalize(v)) < 20:
            raise ValueError("evidence must be a full sentence copied from the notes, or 'none'")
        notes = normalize((info.context or {}).get("notes", ""))
        if notes and normalize(v) not in notes:
            raise ValueError("evidence must be copied word for word from the notes, or be 'none'")
        return v

    @field_validator("found_in_notes")
    @classmethod
    def flag_must_match_evidence(cls, v: bool, info: ValidationInfo) -> bool:
        has_evidence = normalize(str(info.data.get("evidence", "none"))) != "none"
        if v and not has_evidence:
            raise ValueError("found_in_notes is true but evidence is 'none'")
        if not v and has_evidence:
            raise ValueError("found_in_notes is false but evidence was given")
        return v


class QuizQuestion(BaseModel):
    question: str = Field(min_length=10)
    answer: str = Field(min_length=2)
    difficulty: Literal["easy", "medium", "hard"]

    @field_validator("question")
    @classmethod
    def must_be_question(cls, v: str) -> str:
        if not v.strip().endswith("?"):
            raise ValueError("question must end with a question mark")
        return v

    @field_validator("answer")
    @classmethod
    def no_yes_no_answers(cls, v: str) -> str:
        if normalize(v).strip(".!") in YES_NO:
            raise ValueError("answer must be a specific fact, not yes/no or true/false")
        return v


class Grade(BaseModel):
    reasoning: str = Field(min_length=3)
    correct: bool
    feedback: str = Field(min_length=3)
