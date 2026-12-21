"""Answer questions using only the user's notes, with the supporting sentence shown."""

from dataclasses import dataclass, field

from study_assistant import config
from study_assistant.llm import CallResult, chat_validated, schema_text
from study_assistant.notes import Chunk, search
from study_assistant.schemas import GroundedAnswer

SYSTEM_PROMPT = (
    "You are a study assistant. Answer ONLY using the notes provided.\n"
    "Step 1: In 'evidence', copy ONE sentence from the notes word for word that "
    "directly answers the question. The sentence must contain the specific thing "
    "the question asks about. A related but different fact does not count. If no "
    "sentence directly answers the question, write 'none'.\n"
    "Step 2: Set found_in_notes to true only if evidence is not 'none'.\n"
    "Step 3: Write a short answer based only on the evidence, and set source to the "
    "file name. If evidence is 'none', answer 'Not found in notes.' and set source to 'none'.\n"
    "Reply ONLY with valid JSON matching the schema."
)

NOT_FOUND = GroundedAnswer(evidence="none", found_in_notes=False, answer="Not found in notes.", source="none")


@dataclass
class QAResult:
    answer: GroundedAnswer | None
    chunks: list[Chunk] = field(default_factory=list)
    call: CallResult | None = None


def build_messages(question: str, relevant: list[Chunk]) -> list[dict]:
    context = "\n\n".join(f"[Source: {c.source}]\n{c.text}" for c in relevant)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"NOTES:\n{context}\n\nQUESTION: {question}\n\nJSON schema:\n{schema_text(GroundedAnswer)}",
        },
    ]


def ask(question: str, chunks: list[Chunk], model: str = config.DEFAULT_MODEL) -> QAResult:
    relevant = search(question, chunks)
    if not relevant:
        # No keyword matched, so the model is not called at all.
        return QAResult(NOT_FOUND, [])

    context = {"notes": " ".join(c.text for c in relevant)}
    call = chat_validated(GroundedAnswer, build_messages(question, relevant), model=model, context=context)
    return QAResult(call.result, relevant, call)
