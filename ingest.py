# ingest.py
# Build the vector index for Infrared-GPT (RAG).
# - Walks data/ recursively
# - Extracts text (PDF/.txt/.md/.html-as-text)
# - Chunks -> Embeds -> Stores in Chroma (.chroma/)
#
# Run:  python ingest.py

from pathlib import Path
from typing import Iterable, Tuple
import sys

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# Project config
from config import EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP

DATA_ROOT = Path("data")
CHROMA_DIR = ".chroma"
COLLECTION_NAME = "ir_docs"


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> Iterable[str]:
    """
    Simple word-based chunker. Keeps a bit of overlap so concepts don't get split awkwardly.
    """
    words = text.split()
    n = len(words)
    if n == 0:
        return
    i = 0
    step = max(1, size - overlap)
    while i < n:
        yield " ".join(words[i : i + size])
        i += step


def load_text(p: Path) -> str:
    """
    Extract plain text from a file. PDFs via pypdf; others via read_text().
    Falls back gracefully if a PDF has extraction issues.
    """
    suffix = p.suffix.lower()
    try:
        if suffix == ".pdf":
            pdf = PdfReader(str(p))
            pages = []
            for pg in pdf.pages:
                pages.append(pg.extract_text() or "")
            return "\n".join(pages)
        else:
            return p.read_text(errors="ignore")
    except Exception as e:
        print(f"[WARN] Could not extract text from {p}: {e}", file=sys.stderr)
        return ""


def detect_tags(p: Path) -> str:
    """
    Use subfolder path under data/ as comma-separated tags (string, per Chroma metadata rules).
    Example: data/physics/emissivity/xyz.pdf -> 'physics,emissivity'
    """
    try:
        parts = p.relative_to(DATA_ROOT).parts[:-1]  # folders only
    except ValueError:
        # file not under data/ (shouldn't happen), mark as misc
        parts = ()
    return ",".join(parts) if parts else "misc"


def main() -> None:
    if not DATA_ROOT.exists():
        print(f"[ERROR] '{DATA_ROOT}/' not found. Create it and add documents first.")
        sys.exit(1)

    print("[INFO] Loading embedding model:", EMBEDDING_MODEL)
    embed_model = SentenceTransformer(EMBEDDING_MODEL)

    print(f"[INFO] Opening Chroma at '{CHROMA_DIR}' (collection: {COLLECTION_NAME})")
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    col = client.get_or_create_collection(COLLECTION_NAME)

    files = [p for p in DATA_ROOT.rglob("*") if p.is_file()]
    if not files:
        print(f"[WARN] No files found under '{DATA_ROOT}/'. Add PDFs/text and run again.")
        return

    total_chunks = 0
    for fp in files:
        text = load_text(fp)
        # normalize whitespace a bit
        text = " ".join(text.split())
        if not text:
            print(f"[SKIP] Empty or unreadable: {fp}")
            continue

        tags = detect_tags(fp)  # string (not list)
        chunks = list(chunk_text(text))
        if not chunks:
            print(f"[SKIP] No chunks produced: {fp}")
            continue

        # Build records and add in batches (optional; here we do one by one for clarity)
        added = 0
        for i, ch in enumerate(chunks):
            uid = f"{fp.as_posix()}::{i}"
            emb = embed_model.encode(ch).tolist()
            col.add(
                ids=[uid],
                documents=[ch],
                metadatas=[{
                    "source": fp.name,     # short filename shown in citations
                    "path": str(fp),       # full path (for your reference)
                    "tags": tags,          # string per Chroma's metadata requirements
                    "order": i             # chunk order within the file
                }],
                embeddings=[emb],
            )
            added += 1

        total_chunks += added
        print(f"[OK] {fp}  ->  {added} chunks")

    print(f"\n[DONE] Ingestion complete. Files: {len(files)} | Chunks: {total_chunks}")
    print(f"[INFO] Index stored in '{CHROMA_DIR}/' (collection '{COLLECTION_NAME}').")


if __name__ == "__main__":
    main()

