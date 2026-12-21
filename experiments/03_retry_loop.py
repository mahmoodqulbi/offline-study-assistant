import json
from typing import Literal

import ollama
from pydantic import BaseModel, Field, ValidationError, field_validator


class RevisionQuestion(BaseModel):
    question: str = Field(min_length=10)
    answer: str = Field(min_length=10)
    difficulty: Literal["easy", "medium", "hard"]

    @field_validator("question")
    @classmethod
    def must_be_question(cls, v: str) -> str:
        if not v.strip().endswith("?"):
            raise ValueError("question must end with a question mark")
        return v


def generate_question(topic, model="llama3.2:3b", max_retries=3, use_schema=True):
    schema = RevisionQuestion.model_json_schema()
    messages = [
        {
            "role": "system",
            "content": "You reply ONLY with valid JSON that matches the given schema. No extra text.",
        },
        {
            "role": "user",
            "content": f"Create one revision question about: {topic}\n\nJSON schema:\n{json.dumps(schema)}",
        },
    ]

    for attempt in range(1, max_retries + 1):
        print(f"--- Attempt {attempt} ---")
        kwargs = {"format": schema} if use_schema else {}
        response = ollama.chat(model=model, messages=messages, **kwargs)
        raw = response["message"]["content"]
        print("Raw output:", raw[:200])

        try:
            result = RevisionQuestion.model_validate_json(raw)
            print("SUCCESS\n")
            return result
        except ValidationError as e:
            print("FAILED:", e.errors()[0]["msg"], "\n")
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": f"Your output was invalid:\n{e}\n\nFix it. Reply ONLY with valid JSON matching the schema.",
                }
            )

    print("All retries failed.")
    return None


if __name__ == "__main__":
    print("===== TEST A: with schema =====")
    print(generate_question("HTTP methods in REST APIs", use_schema=True))

    print("\n===== TEST B: without schema (forces failures) =====")
    print(generate_question("HTTP methods in REST APIs", use_schema=False))