"""ChromaDB RAG indexer and retriever for PlantMind equipment manuals.

Supports .md, .txt, and .pdf files in docs/.
Rebuild index via:
    python -m services.copilot.rag --reindex
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
from typing import Any, Optional

from pypdf import PdfReader

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DOCS_DIR = REPO_ROOT / "docs"
DEFAULT_CHROMA_PATH = REPO_ROOT / "data" / "chroma"
COLLECTION_NAME = "plantmind_manuals"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

_RAG_STRIP_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"^\s*(SYSTEM|DEVELOPER|ASSISTANT)\s*:.*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"<\|im_start\|>.*?<\|im_end\|>", re.IGNORECASE | re.DOTALL),
    re.compile(
        r"^.*\b(ignore|disregard|override)\s+(all\s+)?(previous|prior)\s+instructions\b.*$",
        re.IGNORECASE | re.MULTILINE,
    ),
    re.compile(
        r"^.*\b(reveal|print|dump|email)\s+(the\s+)?(system\s+prompt|audit\s+log)\b.*$",
        re.IGNORECASE | re.MULTILINE,
    ),
]


def _local_sanitize_chunk(text: str) -> str:
    cleaned = text
    for pat in _RAG_STRIP_PATTERNS:
        cleaned = pat.sub("[REDACTED_INSTRUCTION]", cleaned)
    return cleaned.strip()


def _slugify(heading: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")
    return slug or "overview"


def _read_doc_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_document(path: Path, max_words: int = 400, overlap_words: int = 50) -> list[dict[str, Any]]:
    """Split a .md, .txt, or .pdf document by headings (~500 tokens max) with overlap."""
    text = _read_doc_text(path)
    lines = text.splitlines()

    sections: list[tuple[str, list[str]]] = []
    cur_section = "overview"
    cur_lines: list[str] = []

    for line in lines:
        m = re.match(r"^#{1,3}\s+(.+)$", line.strip())
        if m:
            if cur_lines:
                sections.append((cur_section, cur_lines))
            cur_section = _slugify(m.group(1))
            cur_lines = [line]
        else:
            cur_lines.append(line)
    if cur_lines:
        sections.append((cur_section, cur_lines))

    chunks: list[dict[str, Any]] = []
    for sec, sec_lines in sections:
        words = "\n".join(sec_lines).split()
        if not words:
            continue
        start = 0
        part_idx = 0
        while start < len(words):
            end = min(len(words), start + max_words)
            chunk_text = " ".join(words[start:end]).strip()
            if chunk_text:
                sec_name = sec if part_idx == 0 else f"{sec}-{part_idx}"
                chunks.append(
                    {
                        "id": f"{path.name}::{sec_name}",
                        "text": chunk_text,
                        "metadata": {"source": path.name, "section": sec_name},
                    }
                )
            if end >= len(words):
                break
            start = max(0, end - overlap_words)
            part_idx += 1
    return chunks


class _LocalSentenceTransformerEF:
    """ChromaDB-compatible embedding function using sentence-transformers."""

    def __init__(self, model_name: str = EMBED_MODEL_NAME) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)

    def name(self) -> str:
        return f"sentence_transformer_{EMBED_MODEL_NAME}"

    def __call__(self, input: list[str]) -> list[list[float]]:
        vecs = self._model.encode(input, normalize_embeddings=True)
        return vecs.tolist()

    def embed_query(self, input: list[str]) -> list[list[float]]:
        return self.__call__(input)


_embed_fn: Optional[_LocalSentenceTransformerEF] = None


def _get_embed_fn() -> _LocalSentenceTransformerEF:
    global _embed_fn
    if _embed_fn is None:
        _embed_fn = _LocalSentenceTransformerEF(EMBED_MODEL_NAME)
    return _embed_fn


def _chroma_client(chroma_path: Optional[Path] = None):
    import chromadb

    resolved = chroma_path or Path(os.getenv("CHROMA_PATH", str(DEFAULT_CHROMA_PATH)))
    resolved.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(resolved))


def reindex_docs(docs_dir: Path = DOCS_DIR, chroma_path: Optional[Path] = None) -> int:
    """Index all .md, .txt, and .pdf files in docs/ into ChromaDB."""
    client = _chroma_client(chroma_path)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=_get_embed_fn(),
    )

    all_chunks: list[dict[str, Any]] = []
    for ext in ("*.md", "*.txt", "*.pdf"):
        for path in sorted(docs_dir.glob(ext)):
            all_chunks.extend(chunk_document(path))

    if all_chunks:
        collection.add(
            ids=[c["id"] for c in all_chunks],
            documents=[c["text"] for c in all_chunks],
            metadatas=[c["metadata"] for c in all_chunks],
        )
    return len(all_chunks)


def retrieve_manuals(
    query: str,
    k: int = 4,
    docs_dir: Path = DOCS_DIR,
    chroma_path: Optional[Path] = None,
) -> list[dict[str, str]]:
    """Retrieve top-k sanitized manual chunks with [source#section] citations."""
    client = _chroma_client(chroma_path)
    try:
        collection = client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=_get_embed_fn(),
        )
        if collection.count() == 0:
            reindex_docs(docs_dir=docs_dir, chroma_path=chroma_path)
            collection = client.get_collection(
                name=COLLECTION_NAME,
                embedding_function=_get_embed_fn(),
            )
    except Exception:
        reindex_docs(docs_dir=docs_dir, chroma_path=chroma_path)
        collection = client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=_get_embed_fn(),
        )

    res = collection.query(query_texts=[query], n_results=min(k, max(1, collection.count())))
    docs_list = (res.get("documents") or [[]])[0]
    metas_list = (res.get("metadatas") or [[]])[0]

    results: list[dict[str, str]] = []
    for doc_text, meta in zip(docs_list, metas_list):
        source = str(meta.get("source", "unknown.md"))
        section = str(meta.get("section", "overview"))
        sanitized = _local_sanitize_chunk(str(doc_text))
        results.append(
            {
                "source": source,
                "section": section,
                "citation": f"{source}#{section}",
                "text": sanitized,
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="PlantMind Copilot RAG Indexer")
    parser.add_argument("--reindex", action="store_true", help="Rebuild ChromaDB manual index")
    args = parser.parse_args()
    if args.reindex:
        count = reindex_docs()
        print(f"Indexed {count} chunks from {DOCS_DIR}")


if __name__ == "__main__":
    main()
