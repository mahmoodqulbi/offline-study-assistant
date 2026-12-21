from study_assistant import qa, quiz
from study_assistant.llm import chat_validated
from study_assistant.notes import build_chunks, load_notes
from study_assistant import config
from study_assistant.schemas import QuizQuestion

GOOD_Q = {"question": "Which method creates a resource?", "answer": "POST", "difficulty": "easy"}


def test_retry_sends_error_back_and_succeeds(fake_ollama):
    fake = fake_ollama('{"question": "broken', GOOD_Q)
    out = chat_validated(QuizQuestion, [{"role": "user", "content": "hi"}])
    assert out.ok and out.attempts == 2
    assert "Invalid output" in fake.calls[1][-1]["content"]


def test_gives_up_after_max_retries(fake_ollama):
    fake_ollama("{}", "{}", "{}")
    out = chat_validated(QuizQuestion, [{"role": "user", "content": "hi"}])
    assert not out.ok and out.attempts == 3 and out.error


def test_unrelated_question_does_not_call_model(fake_ollama):
    fake = fake_ollama()
    chunks = build_chunks(load_notes(config.SAMPLE_NOTES_DIR))
    out = qa.ask("Capital of France?", chunks)
    assert out.answer.answer == "Not found in notes." and fake.calls == []


def test_grounded_answer_end_to_end(fake_ollama):
    fake_ollama({
        "evidence": "In our course example, the API rate limit is 100 requests per minute per user.",
        "found_in_notes": True, "answer": "100 requests per minute", "source": "rest_api.txt",
    })
    chunks = build_chunks(load_notes(config.SAMPLE_NOTES_DIR))
    out = qa.ask("What is the rate limit?", chunks)
    assert out.answer.found_in_notes and "100" in out.answer.answer


def test_number_guard_rejects_wrong_number_without_model(fake_ollama):
    fake = fake_ollama()
    grade = quiz.grade_answer("Rate limit?", "100 requests per minute", "1000 requests per minute")
    assert grade.correct is False and fake.calls == []


def test_give_up_answer_is_graded_locally(fake_ollama):
    fake = fake_ollama()
    grade = quiz.grade_answer("Rate limit?", "100", "I don't know")
    assert grade.correct is False and "100" in grade.feedback and fake.calls == []


def test_model_grades_paraphrase(fake_ollama):
    fake_ollama({"reasoning": "Same method.", "correct": True, "feedback": "Yes, GET retrieves data."})
    assert quiz.grade_answer("Retrieve?", "GET", "You use the GET method").correct
