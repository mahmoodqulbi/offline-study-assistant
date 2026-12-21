"""Load notes, split them into sections, and find the sections that match a question."""

import re
from dataclasses import dataclass
from pathlib import Path

from study_assistant import config

STOPWORDS = {
    "the", "and", "for", "are", "what", "which", "how", "does", "did", "who",
    "why", "when", "where", "with", "that", "this", "from", "into", "can",
    "its", "has", "have", "was", "were", "you", "your", "about", "used",
}


class NotesError(Exception):
    """Raised when notes cannot be found or read. The message says how to fix it."""


@dataclass
class Document:
    source: str
    text: str


@dataclass
class Chunk:
    source: str
    chunk_id: int
    heading: str
    text: str


def read_text_file(path: Path) -> str:
    """Read a text file whatever encoding Windows saved it in."""
    data = path.read_bytes()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def load_notes(folder: Path | str | None = None) -> list[Document]:
    """Read every .txt and .md file in the notes folder.

    With no folder given, uses config.NOTES_DIR and falls back to the bundled
    sample notes when that folder is empty, so the demo works on a fresh clone.
    Raises NotesError with a clear message instead of silently returning nothing.
    """
    if folder is None:
        docs = _load_folder(config.NOTES_DIR) if config.NOTES_DIR.is_dir() else []
        if docs:
            return docs
        return _load_folder(config.SAMPLE_NOTES_DIR, required=True)
    return _load_folder(Path(folder), required=True)


def _load_folder(folder: Path, required: bool = False) -> list[Document]:
    folder = folder.resolve()
    if not folder.is_dir():
        raise NotesError(f"Notes folder not found: {folder}")

    files = sorted(p for p in folder.rglob("*") if p.is_file())
    notes = [p for p in files if p.suffix.lower() in config.NOTE_EXTENSIONS]
    docs = []
    for path in notes:
        text = read_text_file(path).strip()
        if text:
            docs.append(Document(source=str(path.relative_to(folder)), text=text))

    if required and not docs:
        skipped = [p.name for p in files if p.name != ".gitkeep"]
        hint = f" Skipped (unsupported type): {', '.join(skipped)}." if skipped else ""
        raise NotesError(
            f"No .txt or .md notes in {folder}.{hint} "
            "Tip: on Windows, turn on File name extensions to spot names like notes.txt.txt."
        )
    return docs


def _is_heading(block: str) -> bool:
    """A short single line without a full stop, such as 'Status Codes'."""
    line = block.strip()
    return "\n" not in line and len(line) <= 60 and not line.endswith((".", "?", "!", ":"))


def split_sections(text: str, max_chars: int = config.MAX_CHUNK_CHARS) -> list[tuple[str, str]]:
    """Split text by headings and paragraphs instead of fixed character counts.

    Returns (heading, body) pairs. A heading is kept with the paragraph under it,
    so each chunk carries its own context. Very long paragraphs are split on
    sentence boundaries.
    """
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text.replace("\r\n", "\n")) if b.strip()]
    sections: list[tuple[str, str]] = []
    heading = ""
    for block in blocks:
        cleaned = block.lstrip("#").strip()
        if _is_heading(block) or block.startswith("#"):
            if "\n" not in block:
                heading = cleaned
                continue
        for piece in _split_long(block, max_chars):
            sections.append((heading, piece))
    if not sections and heading:
        sections.append((heading, heading))
    return sections


def _split_long(block: str, max_chars: int) -> list[str]:
    if len(block) <= max_chars:
        return [block]
    sentences = re.split(r"(?<=[.!?])\s+", block)
    pieces, current = [], ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def build_chunks(docs: list[Document]) -> list[Chunk]:
    chunks = []
    for doc in docs:
        for i, (heading, body) in enumerate(split_sections(doc.text)):
            text = f"{heading}\n{body}" if heading else body
            chunks.append(Chunk(source=doc.source, chunk_id=i, heading=heading, text=text))
    return chunks


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if (len(w) > 2 or w.isdigit()) and w not in STOPWORDS]


def search(query: str, chunks: list[Chunk], top_k: int = config.TOP_K) -> list[Chunk]:
    """Rank chunks by how many distinct question words they contain."""
    query_words = set(tokenize(query))
    scored = []
    for chunk in chunks:
        score = len(query_words & set(tokenize(chunk.text)))
        if score > 0:
            scored.append((score, chunk))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [chunk for _, chunk in scored[:top_k]]
