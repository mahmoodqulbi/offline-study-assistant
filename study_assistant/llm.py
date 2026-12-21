"""One place that talks to Ollama: call, validate with Pydantic, retry on failure."""

import json
import time
from dataclasses import dataclass
from typing import Generic, TypeVar

import ollama
from pydantic import BaseModel, ValidationError

from study_assistant import config

T = TypeVar("T", bound=BaseModel)


class ModelUnavailableError(Exception):
    """Ollama is not running or the model has not been pulled."""


@dataclass
class CallResult(Generic[T]):
    result: T | None
    attempts: int
    seconds: float
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.result is not None


def schema_text(model_cls: type[BaseModel]) -> str:
    return json.dumps(model_cls.model_json_schema())


def chat_validated(
    model_cls: type[T],
    messages: list[dict],
    model: str = config.DEFAULT_MODEL,
    temperature: float = 0.0,
    seed: int | None = config.SEED,
    context: dict | None = None,
    max_retries: int = config.MAX_RETRIES,
) -> CallResult[T]:
    """Ask the model for JSON that matches model_cls.

    The JSON Schema is passed to Ollama's `format` so the model is forced into
    the right shape. If Pydantic still rejects the reply, the wrong output and
    the exact error go back to the model so it can fix them.
    """
    schema = model_cls.model_json_schema()
    messages = list(messages)
    options = {"temperature": temperature}
    if seed is not None:
        options["seed"] = seed

    start = time.perf_counter()
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            response = ollama.chat(model=model, messages=messages, format=schema, options=options)
        except ollama.ResponseError as e:
            raise ModelUnavailableError(
                f"Ollama could not run '{model}': {e}. Try: ollama pull {model}"
            ) from e
        except ConnectionError as e:
            raise ModelUnavailableError("Cannot reach Ollama. Is the Ollama app running?") from e

        raw = response["message"]["content"]
        try:
            result = model_cls.model_validate_json(raw, context=context)
            return CallResult(result, attempt, time.perf_counter() - start)
        except ValidationError as e:
            last_error = e.errors()[0]["msg"]
            messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": f"Invalid output:\n{e}\n\nFix it. Reply ONLY with valid JSON matching the schema.",
            })

    return CallResult(None, max_retries, time.perf_counter() - start, last_error)


def warm_up(model: str) -> None:
    """Load the model into memory so load time does not distort timings."""
    ollama.chat(model=model, messages=[{"role": "user", "content": "Hi"}], options={"num_predict": 1})


def unload(model: str) -> None:
    """Free RAM before the next model starts."""
    try:
        ollama.generate(model=model, prompt="", keep_alive=0)
    except Exception:
        pass
