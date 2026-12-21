import os
from pathlib import Path

import pytest

from study_assistant import config
from study_assistant.notes import NotesError, build_chunks, load_notes, search, split_sections


def test_default_notes_work_from_any_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the old bug: relative "notes" path broke here
    monkeypatch.setattr(config, "NOTES_DIR", tmp_path / "missing")
    docs = load_notes()
    assert [d.source for d in docs] == ["rest_api.txt"]


def test_user_notes_take_priority_over_samples(tmp_path, monkeypatch):
    (tmp_path / "os.md").write_text("Operating Systems\n\nA process is a running program.", encoding="utf-8")
    monkeypatch.setattr(config, "NOTES_DIR", tmp_path)
    assert [d.source for d in load_notes()] == ["os.md"]


def test_subfolders_are_read(tmp_path):
    (tmp_path / "week1").mkdir()
    (tmp_path / "week1" / "intro.txt").write_text("Some notes here.", encoding="utf-8")
    assert [d.source for d in load_notes(tmp_path)] == [os.path.join("week1", "intro.txt")]


def test_missing_folder_gives_clear_error(tmp_path):
    with pytest.raises(NotesError, match="not found"):
        load_notes(tmp_path / "nope")


def test_unsupported_files_are_named_in_error(tmp_path):
    (tmp_path / "lecture.docx").write_bytes(b"x")
    with pytest.raises(NotesError, match="lecture.docx"):
        load_notes(tmp_path)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
def test_windows_encodings(tmp_path, encoding):
    (tmp_path / "n.txt").write_text("Caf\u00e9 notes about REST.", encoding=encoding)
    assert "Caf\u00e9" in load_notes(tmp_path)[0].text


def test_sections_keep_heading_with_paragraph():
    text = "Status Codes\n\n200 means OK.\n404 means Not Found.\n\nCourse Example\n\nRate limit is 100."
    assert split_sections(text) == [
        ("Status Codes", "200 means OK.\n404 means Not Found."),
        ("Course Example", "Rate limit is 100."),
    ]


def test_long_paragraph_is_split_on_sentences():
    text = " ".join(f"Sentence number {i} is here." for i in range(100))
    pieces = split_sections(text, max_chars=200)
    assert len(pieces) > 1
    assert all(len(body) <= 200 for _, body in pieces)


def test_search_finds_rate_limit_section():
    chunks = build_chunks(load_notes(config.SAMPLE_NOTES_DIR))
    top = search("What is the rate limit?", chunks)
    assert "100 requests per minute" in top[0].text


def test_search_returns_nothing_for_unrelated_question():
    chunks = build_chunks(load_notes(config.SAMPLE_NOTES_DIR))
    assert search("Capital of France?", chunks) == []
