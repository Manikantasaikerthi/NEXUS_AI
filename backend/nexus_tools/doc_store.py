"""Local document upload parsing and chunk retrieval (RAG) for TXT/MD/CSV/JSON/PDF."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

_WORD_RE = re.compile(r"[a-z0-9]+")
_ALLOWED_EXTS = {".txt", ".md", ".csv", ".json", ".py", ".pdf", ".log"}


@dataclass
class DocChunk:
    doc_name: str
    chunk_id: int
    text: str
    tokens: Counter[str]


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def extract_text_from_file(file_path: Path) -> str:
    """Extract plain text from a supported local file."""
    ext = file_path.suffix.lower()
    if ext not in _ALLOWED_EXTS:
        raise ValueError(f"Unsupported file type '{ext}'. Allowed: {sorted(_ALLOWED_EXTS)}")
    if ext == ".pdf":
        reader = PdfReader(str(file_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(p.strip() for p in pages if p.strip())
    return file_path.read_text(encoding="utf-8", errors="replace")


def chunk_text(text: str, chunk_chars: int = 600, overlap: int = 100) -> list[str]:
    """Split text into overlapping character chunks."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_chars)
        chunks.append(cleaned[start:end])
        if end >= len(cleaned):
            break
        start = max(0, end - overlap)
    return chunks


class DocumentStore:
    """Stores uploaded documents in memory and retrieves relevant chunks."""

    def __init__(self, upload_dir: str | Path = "uploads") -> None:
        self.upload_dir = Path(upload_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.chunks: list[DocChunk] = []
        self.doc_names: list[str] = []

    def add_file(self, filename: str, content: bytes) -> dict[str, int | str]:
        """Save an uploaded file safely, extract text, and index its chunks."""
        safe_name = Path(filename).name
        if not safe_name:
            raise ValueError("Invalid filename.")
        dest = (self.upload_dir / safe_name).resolve()
        if dest.parent != self.upload_dir.resolve():
            raise ValueError("Path traversal rejected.")

        dest.write_bytes(content)
        text = extract_text_from_file(dest)
        pieces = chunk_text(text)

        # Replace existing chunks if the same filename is re-uploaded.
        self.chunks = [c for c in self.chunks if c.doc_name != safe_name]
        if safe_name not in self.doc_names:
            self.doc_names.append(safe_name)

        for idx, piece in enumerate(pieces):
            self.chunks.append(
                DocChunk(
                    doc_name=safe_name,
                    chunk_id=idx,
                    text=piece,
                    tokens=Counter(_tokenize(piece)),
                )
            )
        return {"filename": safe_name, "chars": len(text), "chunks": len(pieces)}

    def search(self, query: str, top_k: int = 3) -> list[DocChunk]:
        """Retrieve top-k chunks using TF-IDF-like cosine overlap."""
        if not self.chunks:
            return []
        q_tokens = Counter(_tokenize(query))
        if not q_tokens:
            return self.chunks[:top_k]

        n_docs = len(self.chunks)
        scored: list[tuple[float, DocChunk]] = []
        for chunk in self.chunks:
            overlap = set(q_tokens.keys()) & set(chunk.tokens.keys())
            if not overlap:
                continue
            score = 0.0
            for tok in overlap:
                df = sum(1 for c in self.chunks if tok in c.tokens)
                idf = math.log((1 + n_docs) / (1 + df)) + 1.0
                score += q_tokens[tok] * chunk.tokens[tok] * idf
            norm = math.sqrt(sum(v * v for v in chunk.tokens.values())) + 1e-6
            scored.append((score / norm, chunk))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [chunk for _, chunk in scored[:top_k]]

    def clear(self) -> None:
        self.chunks.clear()
        self.doc_names.clear()
