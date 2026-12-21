"""Drive the Streamlit page headlessly with a fake model."""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from study_assistant import config  # noqa: E402

EVIDENCE = "In our course example, the API rate limit is 100 requests per minute per user."


def fake_chat(model, messages, format=None, options=None):
    props = (format or {}).get("properties", {})
    if "evidence" in props:
        reply = {"evidence": EVIDENCE, "found_in_notes": True, "answer": "100 requests per minute",
                 "source": "rest_api.txt"}
    elif "reasoning" in props:
        reply = {"reasoning": "Same fact.", "correct": True, "feedback": "Well done."}
    else:
        reply = {"question": "What is the API rate limit?", "answer": "100 requests per minute",
                 "difficulty": "easy"}
    return {"message": {"content": json.dumps(reply)}}


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.setattr("study_assistant.llm.ollama.chat", fake_chat)
    monkeypatch.setattr("ollama.list", lambda: SimpleNamespace(models=[SimpleNamespace(model="llama3.2:3b")]))
    monkeypatch.setattr(config, "NOTES_DIR", tmp_path / "notes")
    at = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception
    return at


def test_page_loads_demo_notes(app):
    assert "demo notes" in " ".join(c.value for c in app.sidebar.caption)
    assert app.sidebar.selectbox[0].value == "llama3.2:3b"


def test_ask_shows_answer_evidence_and_source(app):
    app.chat_input[0].set_value("What is the rate limit?").run()
    assert not app.exception
    assert "100 requests per minute" in " ".join(m.value for m in app.markdown)
    html = " ".join(h.proto.body for h in app.get("html"))
    assert EVIDENCE in html and "rest_api.txt" in html


def test_quiz_flow_reaches_results(app):
    def click(*labels):
        next(b for b in app.button if b.label in labels).click().run()

    app.number_input[0].set_value(2)
    click("Start quiz")
    for _ in range(2):
        app.text_input[0].input("100 per minute")
        click("Submit answer")
        assert "Correct." in " ".join(h.proto.body for h in app.get("html"))
        click("Next question", "See results")
    assert app.metric[0].value == "2 / 2"
    assert "All answers correct" in " ".join(h.proto.body for h in app.get("html"))
    assert not app.exception
