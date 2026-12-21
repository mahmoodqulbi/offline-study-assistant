"""Menu-based study assistant.

Run from the project folder:
    python -m study_assistant
    python -m study_assistant --model gemma2:2b --notes "D:/My Notes"
"""

import argparse
import random
import sys
from pathlib import Path

from study_assistant import config, qa, quiz
from study_assistant.llm import ModelUnavailableError
from study_assistant.notes import Chunk, NotesError, build_chunks, load_notes

MENU = """
1) Ask a question about my notes
2) Quiz me
3) Reload notes
4) Quit
"""


class Session:
    def __init__(self, model: str, notes_dir: Path | None):
        self.model = model
        self.notes_dir = notes_dir
        self.chunks: list[Chunk] = []

    def reload(self) -> None:
        docs = load_notes(self.notes_dir)
        self.chunks = build_chunks(docs)
        names = ", ".join(d.source for d in docs)
        print(f"Loaded {len(docs)} file(s), {len(self.chunks)} section(s): {names}")


def ask_mode(session: Session) -> None:
    print("Ask a question. Press Enter on an empty line to go back.")
    while True:
        question = input("\nQuestion: ").strip()
        if not question:
            return
        print("Thinking...")
        out = qa.ask(question, session.chunks, model=session.model)
        if out.answer is None:
            print("The model could not produce a valid answer. Try rephrasing.")
            continue
        a = out.answer
        print(f"\nAnswer:   {a.answer}")
        if a.found_in_notes:
            print(f"Evidence: \"{a.evidence}\"")
            print(f"Source:   {a.source}")
        if out.call and out.call.attempts > 1:
            print(f"(needed {out.call.attempts} attempts)")


def quiz_mode(session: Session) -> None:
    usable = [c for c in session.chunks if len(c.text) >= config.MIN_QUIZ_CHUNK_CHARS]
    if not usable:
        print("Your notes are too short to make questions from. Add more notes and reload.")
        return

    raw = input(f"How many questions? (1-{len(usable)}, default 3): ").strip()
    n = max(1, min(int(raw) if raw.isdigit() else 3, len(usable)))

    score, asked, to_revise = 0, 0, []
    for i, chunk in enumerate(random.sample(usable, n), start=1):
        print(f"\nWriting question {i} of {n}...")
        q = quiz.generate_question(chunk.text, model=session.model).result
        if q is None:
            print("Could not write a valid question for this section. Skipping.")
            continue

        asked += 1
        print(f"\nQ{i} [{q.difficulty}]  ({chunk.source} - {chunk.heading or 'section ' + str(chunk.chunk_id)})")
        print(q.question)
        student = input("Your answer: ")

        grade = quiz.grade_answer(q.question, q.answer, student, model=session.model)
        if grade is None:
            print(f"Could not grade this answer. Reference answer: {q.answer}")
            continue
        print("CORRECT" if grade.correct else "INCORRECT", "-", grade.feedback)
        if grade.correct:
            score += 1
        else:
            to_revise.append((q.question, q.answer, chunk.source))

    print(f"\nFinal score: {score} / {asked}")
    if to_revise:
        print("\nTo revise:")
        for question, answer, source in to_revise:
            print(f"  - {question}\n    Answer: {answer}  ({source})")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Offline study assistant powered by Ollama.")
    parser.add_argument("--model", default=config.DEFAULT_MODEL, help=f"Ollama model (default {config.DEFAULT_MODEL})")
    parser.add_argument("--notes", type=Path, default=None, help="Folder with .txt/.md notes (default: ./notes, then ./sample_notes)")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    session = Session(args.model, args.notes)
    print(f"Offline Study Assistant  |  model: {session.model}")

    try:
        session.reload()
    except NotesError as e:
        sys.exit(f"Error: {e}")

    actions = {"1": ask_mode, "2": quiz_mode}
    while True:
        choice = input(MENU + "Choose: ").strip()
        try:
            if choice in actions:
                actions[choice](session)
            elif choice == "3":
                session.reload()
            elif choice in ("4", "q", "quit", "exit"):
                print("Goodbye.")
                return
            else:
                print("Please choose 1, 2, 3 or 4.")
        except NotesError as e:
            print(f"Error: {e}")
        except ModelUnavailableError as e:
            sys.exit(f"Error: {e}")
        except KeyboardInterrupt:
            print("\nBack to menu.")


if __name__ == "__main__":
    main()
