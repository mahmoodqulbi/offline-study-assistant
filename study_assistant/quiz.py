"""Generate revision questions from notes and grade the student's answers."""

import re

from study_assistant import config
from study_assistant.llm import chat_validated, schema_text
from study_assistant.schemas import Grade, QuizQuestion

GIVE_UP = {"", "idk", "i don't know", "i dont know", "dont know", "don't know", "no idea", "skip", "pass"}

GENERATE_PROMPT = (
    "You write revision questions for students. Use ONLY the notes provided. "
    "Write one clear question that starts with What, Which, How many or Name, and "
    "ends with a question mark. Do NOT write yes/no or true/false questions. The "
    "answer must be a short, specific fact that is stated in the notes. "
    "Reply ONLY with valid JSON matching the schema."
)

GRADE_PROMPT = (
    "You are a fair examiner. First, in 'reasoning', compare the student's answer "
    "with the reference answer. The student may phrase the answer differently, or "
    "write a full sentence where the reference is short; that is fine if the facts "
    "are the same. Then set 'correct' to true only if the student's answer states "
    "the same fact as the reference. Finally, write one short sentence of feedback "
    "that mentions the correct fact. Reply ONLY with valid JSON matching the schema."
)


def generation_messages(chunk_text: str) -> list[dict]:
    return [
        {"role": "system", "content": GENERATE_PROMPT},
        {"role": "user", "content": f"NOTES:\n{chunk_text}\n\nJSON schema:\n{schema_text(QuizQuestion)}"},
    ]


def grading_messages(question: str, reference: str, student: str) -> list[dict]:
    return [
        {"role": "system", "content": GRADE_PROMPT},
        {
            "role": "user",
            "content": (
                f"QUESTION: {question}\nREFERENCE ANSWER: {reference}\n"
                f"STUDENT ANSWER: {student}\n\nJSON schema:\n{schema_text(Grade)}"
            ),
        },
    ]


def numbers_match(reference: str, student: str) -> bool:
    """Every number in the reference must appear in the student's answer.

    Small models sometimes accept '1000' for '100'; this rule catches that
    before the model is asked.
    """
    return set(re.findall(r"\d+", reference)) <= set(re.findall(r"\d+", student))


def generate_question(chunk_text: str, model: str = config.DEFAULT_MODEL, seed: int | None = None):
    return chat_validated(QuizQuestion, generation_messages(chunk_text), model=model, temperature=0.7, seed=seed)


def grade_answer(question: str, reference: str, student: str, model: str = config.DEFAULT_MODEL) -> Grade | None:
    """Grade locally when possible, and ask the model only when needed."""
    cleaned = student.strip().lower().rstrip(".!")
    if cleaned in GIVE_UP:
        return Grade(reasoning="No answer was given.", correct=False, feedback=f"The answer is: {reference}")
    if not numbers_match(reference, student):
        return Grade(
            reasoning="The numbers in the answer do not match the reference.",
            correct=False,
            feedback=f"Check the number. The answer is: {reference}",
        )
    return chat_validated(Grade, grading_messages(question, reference, student), model=model).result
