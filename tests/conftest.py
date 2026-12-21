import json

import pytest


class FakeOllama:
    """Replaces ollama.chat with a queue of canned replies, so tests run without a model."""

    def __init__(self, replies):
        self.replies = [r if isinstance(r, str) else json.dumps(r) for r in replies]
        self.calls = []

    def __call__(self, model, messages, format=None, options=None):
        self.calls.append(list(messages))
        return {"message": {"content": self.replies.pop(0)}}


@pytest.fixture
def fake_ollama(monkeypatch):
    def install(*replies):
        fake = FakeOllama(replies)
        monkeypatch.setattr("study_assistant.llm.ollama.chat", fake)
        return fake

    return install
