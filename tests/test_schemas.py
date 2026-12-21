import pytest
from pydantic import ValidationError

from study_assistant.schemas import GroundedAnswer, QuizQuestion

NOTES = {"notes": "201 means Created, a new resource was created successfully."}


def test_evidence_must_be_in_notes():
    with pytest.raises(ValidationError, match="word for word"):
        GroundedAnswer.model_validate(
            {"evidence": "201 means the request was fully accepted.", "found_in_notes": True,
             "answer": "Created", "source": "rest_api.txt"},
            context=NOTES,
        )


def test_evidence_ignores_case_and_spacing():
    a = GroundedAnswer.model_validate(
        {"evidence": "201 means created,   a new resource was created successfully.",
         "found_in_notes": True, "answer": "Created", "source": "rest_api.txt"},
        context=NOTES,
    )
    assert a.found_in_notes


def test_found_flag_must_match_evidence():
    with pytest.raises(ValidationError, match="evidence is 'none'"):
        GroundedAnswer.model_validate(
            {"evidence": "none", "found_in_notes": True, "answer": "Created", "source": "x"}, context=NOTES
        )


def test_question_must_end_with_question_mark():
    with pytest.raises(ValidationError, match="question mark"):
        QuizQuestion(question="Name the method that deletes", answer="DELETE", difficulty="easy")


@pytest.mark.parametrize("answer", ["Yes", "no.", "TRUE", "false"])
def test_yes_no_answers_rejected(answer):
    with pytest.raises(ValidationError, match="yes/no"):
        QuizQuestion(question="Is GET idempotent?", answer=answer, difficulty="easy")
