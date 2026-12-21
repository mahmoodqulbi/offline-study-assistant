import json
from typing import Literal

import ollama
from pydantic import BaseModel, ValidationError


class RevisionQuestion(BaseModel):
    question: str
    answer: str
    difficulty: Literal["easy", "medium", "hard"]


schema = RevisionQuestion.model_json_schema()
print("=== JSON SCHEMA ===")
print(json.dumps(schema, indent=2))

response = ollama.chat(
    model="llama3.2:3b",
    messages=[
        {"role": "user", "content": "Create one revision question about REST APIs."}
    ],
    format=schema,
)

raw = response["message"]["content"]
print("\n=== RAW MODEL OUTPUT ===")
print(raw)

try:
    q = RevisionQuestion.model_validate_json(raw)
    print("\n=== VALIDATED OBJECT ===")
    print(q)
    print("Question:", q.question)
except ValidationError as e:
    print("\nValidation failed:")
    print(e)