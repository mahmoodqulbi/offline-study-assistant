"""Web interface for the Offline Study Assistant.

Run from the project folder:
    streamlit run app.py

Everything runs on this computer: Streamlit serves the page on localhost and
the models run through Ollama.
"""

import random
from html import escape
from pathlib import Path

import ollama
import streamlit as st

from study_assistant import __version__, config, qa, quiz
from study_assistant.llm import ModelUnavailableError
from study_assistant.notes import NotesError, build_chunks, load_notes

REPO_URL = "https://github.com/mahmoodqulbi/offline-study-assistant"

st.set_page_config(page_title="Offline Study Assistant", layout="wide", initial_sidebar_state="expanded")

STYLES = """
<style>
:root {
  --ink: #111827; --muted: #6b7280; --line: #e5e7eb; --soft: #f7f7f8;
  --ok: #166534; --ok-bg: #f0fdf4; --bad: #991b1b; --bad-bg: #fef2f2;
}
html, body, [class*="css"], .stMarkdown, button, input, textarea {
  font-family: "Inter", "Segoe UI", system-ui, -apple-system, Roboto, Helvetica, Arial, sans-serif;
}
#MainMenu, footer, [data-testid="stDecoration"] { visibility: hidden; height: 0; }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; padding-bottom: 1rem; max-width: 1100px; }

.app-header { display: flex; justify-content: space-between; align-items: flex-end;
  border-bottom: 1px solid var(--line); padding-bottom: 1rem; margin-bottom: 0.5rem; }
.app-header h1 { font-size: 1.55rem; font-weight: 650; letter-spacing: -0.02em; margin: 0; padding: 0; color: var(--ink); }
.app-header p { color: var(--muted); margin: 0.25rem 0 0 0; font-size: 0.92rem; }
.pills { display: flex; gap: 0.4rem; flex-wrap: wrap; justify-content: flex-end; }
.pill { border: 1px solid var(--line); border-radius: 999px; padding: 0.18rem 0.65rem;
  font-size: 0.78rem; color: #374151; background: #fff; white-space: nowrap; }
.pill .dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 0.4rem; vertical-align: 1px; }

.section-label { font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
  color: var(--muted); margin: 0.4rem 0 0.4rem 0; }
.muted { color: var(--muted); font-size: 0.9rem; }

.evidence { border: 1px solid var(--line); border-left: 3px solid var(--ink); background: var(--soft);
  border-radius: 6px; padding: 0.7rem 0.9rem; margin-top: 0.6rem; }
.evidence .quote { color: #374151; font-size: 0.92rem; line-height: 1.5; }
.evidence .meta { margin-top: 0.45rem; font-size: 0.78rem; color: var(--muted); }
.evidence code, .revise code { font-size: 0.78rem; background: #fff; border: 1px solid var(--line);
  border-radius: 4px; padding: 0.05rem 0.35rem; color: #374151; }

.question-card { border: 1px solid var(--line); border-radius: 8px; padding: 1.1rem 1.2rem; margin: 0.6rem 0 0.8rem 0; }
.question-card .q { font-size: 1.08rem; font-weight: 600; color: var(--ink); line-height: 1.45; }
.question-card .meta { margin-top: 0.4rem; font-size: 0.78rem; color: var(--muted); }

.result { border-radius: 6px; padding: 0.7rem 0.9rem; font-size: 0.92rem; margin-bottom: 0.6rem; }
.result.ok { background: var(--ok-bg); color: var(--ok); border: 1px solid #bbf7d0; }
.result.bad { background: var(--bad-bg); color: var(--bad); border: 1px solid #fecaca; }
.result.neutral { background: var(--soft); color: #374151; border: 1px solid var(--line); }
.result b { font-weight: 600; }

.revise { border-top: 1px solid var(--line); padding: 0.7rem 0; }
.revise .q { font-weight: 600; color: var(--ink); font-size: 0.95rem; }
.revise .a { color: #374151; font-size: 0.9rem; margin-top: 0.15rem; }

.app-footer { border-top: 1px solid var(--line); margin-top: 3rem; padding-top: 0.9rem;
  display: flex; justify-content: space-between; color: var(--muted); font-size: 0.8rem; flex-wrap: wrap; gap: 0.5rem; }
.app-footer a { color: var(--muted); text-decoration: none; border-bottom: 1px solid var(--line); }

[data-baseweb="tab"] p { font-size: 0.95rem; font-weight: 500; }
.app-header > div:first-child { flex: 1; min-width: 0; }
[data-testid="stSidebar"] .stMarkdown p { font-size: 0.88rem; }
.file-row { display: flex; justify-content: space-between; font-size: 0.84rem; padding: 0.28rem 0;
  border-bottom: 1px solid var(--line); color: #374151; }
.file-row span:last-child { color: var(--muted); }
</style>
"""


# ---------------------------------------------------------------------------
# State and helpers
# ---------------------------------------------------------------------------


def init_state() -> None:
    defaults = {"chunks": [], "docs": [], "notes_error": None, "history": [], "quiz": None}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def has_user_notes() -> bool:
    folder = config.NOTES_DIR
    return folder.is_dir() and any(
        p.is_file() and p.suffix.lower() in config.NOTE_EXTENSIONS for p in folder.rglob("*")
    )


def reload_notes() -> None:
    try:
        docs = load_notes()
        st.session_state.docs = docs
        st.session_state.chunks = build_chunks(docs)
        st.session_state.notes_error = None
    except NotesError as e:
        st.session_state.docs, st.session_state.chunks = [], []
        st.session_state.notes_error = str(e)


def save_uploads(files) -> list[str]:
    """Save uploaded .txt/.md files into the notes folder. Returns saved names."""
    config.NOTES_DIR.mkdir(parents=True, exist_ok=True)
    saved = []
    for f in files:
        name = Path(f.name).name  # drop any folder part from the browser
        if Path(name).suffix.lower() not in config.NOTE_EXTENSIONS:
            continue
        (config.NOTES_DIR / name).write_bytes(f.getvalue())
        saved.append(name)
    return saved


@st.cache_data(ttl=30, show_spinner=False)
def installed_models() -> list[str]:
    """Models pulled in Ollama, or an empty list when Ollama is not reachable."""
    try:
        return sorted(m.model for m in ollama.list().models)
    except Exception:
        return []


def label(text: str) -> None:
    st.html(f'<div class="section-label">{escape(text)}</div>')


def sections_by_file() -> dict[str, int]:
    counts: dict[str, int] = {}
    for c in st.session_state.chunks:
        counts[c.source] = counts.get(c.source, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# Header, sidebar, footer
# ---------------------------------------------------------------------------


def header(model: str, online: bool) -> None:
    status = ("#16a34a", "Ollama connected") if online else ("#dc2626", "Ollama offline")
    n_docs = len(st.session_state.docs)
    source = "Your notes" if has_user_notes() else "Demo notes"
    st.html(f"""
    <div class="app-header">
      <div>
        <h1>Offline Study Assistant</h1>
        <p>Grounded answers and revision quizzes from your own notes. Runs entirely on this device.</p>
      </div>
      <div class="pills">
        <span class="pill"><span class="dot" style="background:{status[0]}"></span>{status[1]}</span>
        <span class="pill">Model: {escape(model)}</span>
        <span class="pill">{source}: {n_docs} file{'s' if n_docs != 1 else ''}</span>
      </div>
    </div>
    """)


def footer() -> None:
    st.html(f"""
    <div class="app-footer">
      <span>Offline Study Assistant v{__version__} &middot; Local models via Ollama &middot; No data leaves this device</span>
      <span><a href="{REPO_URL}" target="_blank">Source on GitHub</a></span>
    </div>
    """)


def sidebar() -> tuple[str, bool]:
    with st.sidebar:
        label("Model")
        models = installed_models()
        online = bool(models)
        if not online:
            st.warning("Ollama is not reachable. Start the Ollama app, then refresh the page.")
            models = [config.DEFAULT_MODEL]
        elif config.DEFAULT_MODEL not in models:
            st.caption(f"Default model not installed. Run `ollama pull {config.DEFAULT_MODEL}`.")
        default = models.index(config.DEFAULT_MODEL) if config.DEFAULT_MODEL in models else 0
        model = st.selectbox("Model", models, index=default, label_visibility="collapsed")

        st.divider()
        label("Knowledge base")
        if st.session_state.notes_error:
            st.error(st.session_state.notes_error)
        else:
            where = "your notes folder" if has_user_notes() else "the demo notes (sample_notes)"
            st.caption(f"Using {where}: {len(st.session_state.docs)} file(s), "
                       f"{len(st.session_state.chunks)} section(s)")
            rows = "".join(
                f'<div class="file-row"><span>{escape(name)}</span><span>{n} sections</span></div>'
                for name, n in sections_by_file().items()
            )
            if rows:
                st.html(rows)

        with st.form("upload", clear_on_submit=True, border=False):
            files = st.file_uploader("Add notes (.txt, .md)", type=["txt", "md"], accept_multiple_files=True)
            if st.form_submit_button("Save to notes folder", use_container_width=True) and files:
                saved = save_uploads(files)
                reload_notes()
                st.toast(f"Saved {len(saved)} file(s)")
                st.rerun()

        if st.button("Reload notes", use_container_width=True, type="secondary"):
            reload_notes()
            st.toast("Notes reloaded")
            st.rerun()
        st.caption(f"Folder: `{config.NOTES_DIR}`")
    return model, online


# ---------------------------------------------------------------------------
# Ask
# ---------------------------------------------------------------------------


def show_answer(entry: dict) -> None:
    a = entry["answer"]
    if a is None:
        st.html('<div class="result neutral">The model could not produce a valid answer. '
                'Try rephrasing the question.</div>')
        return
    st.markdown(a.answer)
    if a.found_in_notes:
        attempts = entry.get("attempts", 1)
        extra = f" &middot; {attempts} attempts" if attempts > 1 else ""
        st.html(f"""
        <div class="evidence">
          <div class="section-label" style="margin:0 0 0.3rem 0">Evidence</div>
          <div class="quote">&ldquo;{escape(a.evidence)}&rdquo;</div>
          <div class="meta">Source <code>{escape(a.source)}</code>{extra}</div>
        </div>""")
    else:
        st.caption("Nothing in your notes answers this question.")


def ask_tab(model: str) -> None:
    top = st.columns([5, 1])
    with top[0]:
        st.html('<p class="muted">Ask anything covered by your notes. Every answer cites the sentence '
                'it is based on, so you can verify it.</p>')
    with top[1]:
        if st.session_state.history and st.button("Clear", use_container_width=True):
            st.session_state.history = []
            st.rerun()

    conversation = st.container()  # keeps the input box below the messages
    question = st.chat_input("Ask a question about your notes", disabled=not st.session_state.chunks)

    with conversation:
        for entry in st.session_state.history:
            with st.chat_message("user", avatar=":material/person:"):
                st.markdown(entry["question"])
            with st.chat_message("assistant", avatar=":material/description:"):
                show_answer(entry)

    if question:
        with conversation, st.chat_message("user", avatar=":material/person:"):
            st.markdown(question)
        with conversation, st.chat_message("assistant", avatar=":material/description:"):
            with st.spinner("Searching notes and generating answer..."):
                try:
                    out = qa.ask(question, st.session_state.chunks, model=model)
                except ModelUnavailableError as e:
                    st.error(str(e))
                    return
            entry = {"question": question, "answer": out.answer,
                     "attempts": out.call.attempts if out.call else 1}
            show_answer(entry)
        st.session_state.history.append(entry)


# ---------------------------------------------------------------------------
# Quiz
# ---------------------------------------------------------------------------


def usable_chunks():
    return [c for c in st.session_state.chunks if len(c.text) >= config.MIN_QUIZ_CHUNK_CHARS]


def start_quiz(model: str, count: int) -> None:
    picked = random.sample(usable_chunks(), min(count, len(usable_chunks())))
    items = []
    progress = st.progress(0.0, text="Preparing questions...")
    for i, chunk in enumerate(picked, start=1):
        q = quiz.generate_question(chunk.text, model=model).result
        if q is not None:
            items.append({"question": q, "chunk": chunk, "student": None, "grade": None})
        progress.progress(i / len(picked), text=f"Preparing questions... {i} of {len(picked)}")
    progress.empty()
    st.session_state.quiz = {"items": items, "index": 0, "skipped": len(picked) - len(items)}


def quiz_tab(model: str) -> None:
    state = st.session_state.quiz
    if state is None:
        quiz_setup(model)
        return

    items, index = state["items"], state["index"]
    if not items:
        st.html('<div class="result neutral">No questions could be generated. '
                'Try again or choose another model.</div>')
    elif index < len(items):
        quiz_question(model, state, items[index], index, len(items))
        return
    else:
        quiz_results(items, state["skipped"])

    if st.button("Start a new quiz", type="primary"):
        st.session_state.quiz = None
        st.rerun()


def quiz_setup(model: str) -> None:
    usable = usable_chunks()
    st.html('<p class="muted">Questions are generated from random sections of your notes. '
            'Answers are graded for meaning, not exact wording.</p>')
    if not usable:
        st.html('<div class="result neutral">Your notes are too short to generate questions. '
                'Add notes from the sidebar.</div>')
        return
    col, _ = st.columns([1, 2])
    with col:
        count = st.number_input("Number of questions", 1, len(usable), min(5, len(usable)))
        if st.button("Start quiz", type="primary", use_container_width=True):
            try:
                start_quiz(model, int(count))
            except ModelUnavailableError as e:
                st.error(str(e))
                return
            st.rerun()


def quiz_question(model: str, state: dict, item: dict, index: int, total: int) -> None:
    q, chunk = item["question"], item["chunk"]
    st.progress(index / total, text=f"Question {index + 1} of {total}")
    where = chunk.heading or f"Section {chunk.chunk_id}"
    st.html(f"""
    <div class="question-card">
      <div class="q">{escape(q.question)}</div>
      <div class="meta">{escape(q.difficulty.capitalize())} &middot; {escape(chunk.source)} &middot; {escape(where)}</div>
    </div>""")

    if item["grade"] is None:
        with st.form(f"answer_{index}", border=False):
            student = st.text_input("Your answer", placeholder="Type your answer")
            if st.form_submit_button("Submit answer", type="primary"):
                with st.spinner("Grading..."):
                    try:
                        grade = quiz.grade_answer(q.question, q.answer, student, model=model)
                    except ModelUnavailableError as e:
                        st.error(str(e))
                        return
                item["student"] = student
                item["grade"] = grade or False  # False marks "could not grade"
                st.rerun()
        return

    grade = item["grade"]
    if grade is False:
        st.html(f'<div class="result neutral">Could not grade this answer. '
                f'Reference answer: <b>{escape(q.answer)}</b></div>')
    elif grade.correct:
        st.html(f'<div class="result ok"><b>Correct.</b> {escape(grade.feedback)}</div>')
    else:
        st.html(f'<div class="result bad"><b>Incorrect.</b> {escape(grade.feedback)}<br>'
                f'Reference answer: <b>{escape(q.answer)}</b></div>')
    if st.button("Next question" if index + 1 < total else "See results", type="primary"):
        state["index"] += 1
        st.rerun()


def quiz_results(items: list[dict], skipped: int) -> None:
    graded = [i for i in items if i["grade"]]
    score = sum(i["grade"].correct for i in graded)
    cols = st.columns(3)
    cols[0].metric("Score", f"{score} / {len(graded)}")
    cols[1].metric("Accuracy", f"{(100 * score / len(graded)):.0f}%" if graded else "n/a")
    cols[2].metric("To revise", len(items) - score)
    if skipped:
        st.caption(f"{skipped} section(s) skipped because the model could not write a valid question.")

    to_revise = [i for i in items if not (i["grade"] and i["grade"].correct)]
    if to_revise:
        label("To revise")
        st.html("".join(
            f'<div class="revise"><div class="q">{escape(i["question"].question)}</div>'
            f'<div class="a">{escape(i["question"].answer)} &nbsp;<code>{escape(i["chunk"].source)}</code></div></div>'
            for i in to_revise
        ))
    else:
        st.html('<div class="result ok"><b>All answers correct.</b> Nothing to revise.</div>')


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------


def main() -> None:
    init_state()
    if not st.session_state.docs and st.session_state.notes_error is None:
        reload_notes()

    st.html(STYLES)
    model, online = sidebar()
    header(model, online)

    ask, quiz_view = st.tabs(["Ask", "Quiz"])
    with ask:
        ask_tab(model)
    with quiz_view:
        quiz_tab(model)

    footer()


main()
