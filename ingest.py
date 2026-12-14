"""PDF ingestion, cleaning, chunking, embedding, and ChromaDB persistence."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import chromadb
from chromadb.config import Settings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

import config

_HEADER_PATTERNS = [
    re.compile(
        r"^Mirai School of Technology Academic & Hostel Policy Handbook - Official Reference Corpus\s*$",
        re.MULTILINE,
    ),
    re.compile(r"^Document Page \d+ of \d+\s*$", re.MULTILINE),
    re.compile(
        r"^Page \d+ of \d+\s*\|\s*Confidential Assessment Corpus - Do Not Distribute\s*$",
        re.MULTILINE,
    ),
    re.compile(r"^=+\s*$", re.MULTILINE),
]

_SECTION_RE = re.compile(r"^(SECTION\s+\d+(?:\.\d+)?\s*:[^\n]+)", re.MULTILINE)
_CHAPTER_RE = re.compile(r"^(CHAPTER\s+[^\n]*\|\s*MODULE\s+[^\n]+)", re.MULTILINE)


def clean_page_text(raw_text: str) -> str:
    """Remove boilerplate headers/footers and normalize quotes and whitespace."""
    text = raw_text or ""
    # Normalize curly quotes and non-breaking spaces.
    text = (
        text.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u00a0", " ")
    )
    for pattern in _HEADER_PATTERNS:
        text = pattern.sub("", text)

    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_section(page_text: str) -> str:
    """Extract SECTION heading on the page if present, else CHAPTER | MODULE line."""
    sec_match = _SECTION_RE.search(page_text)
    if sec_match:
        return sec_match.group(1).strip()
    chap_match = _CHAPTER_RE.search(page_text)
    if chap_match:
        return chap_match.group(1).strip()
    return "General"


def load_and_chunk_pdf(pdf_path: Path = config.PDF_PATH) -> tuple[int, list[dict]]:
    """Read PDF page by page, clean text, and chunk each page separately."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"Handbook PDF not found at: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    num_pages = len(reader.pages)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[dict] = []
    for page_idx, page_obj in enumerate(reader.pages, start=1):
        cleaned = clean_page_text(page_obj.extract_text() or "")
        section = extract_section(cleaned)
        page_splits = splitter.split_text(cleaned) if cleaned else [""]
        for chunk_idx, chunk_text in enumerate(page_splits):
            chunks.append(
                {
                    "id": f"p{page_idx:02d}_c{chunk_idx:02d}",
                    "text": chunk_text,
                    "metadata": {
                        "page": page_idx,
                        "chunk_index": chunk_idx,
                        "source": pdf_path.name,
                        "section": section,
                    },
                }
            )
    return num_pages, chunks


def _get_chroma_client() -> chromadb.PersistentClient:
    """Create a persistent ChromaDB client with telemetry disabled."""
    return chromadb.PersistentClient(
        path=config.CHROMA_DIR,
        settings=Settings(anonymized_telemetry=False),
    )


def get_collection(rebuild: bool = False):
    """Return the persisted Chroma collection, building and embedding if needed."""
    client = _get_chroma_client()
    existing_names = [
        c.name if hasattr(c, "name") else str(c) for c in client.list_collections()
    ]

    if not rebuild and config.COLLECTION in existing_names:
        collection = client.get_collection(name=config.COLLECTION)
        count = collection.count()
        if count > 0:
            print(
                f"✅ Loaded persisted ChromaDB collection '{config.COLLECTION}' "
                f"({count} chunks) — skipping embedding generation"
            )
            return collection

    if config.COLLECTION in existing_names:
        client.delete_collection(name=config.COLLECTION)

    num_pages, chunks = load_and_chunk_pdf(config.PDF_PATH)
    texts = [c["text"] for c in chunks]
    ids = [c["id"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    embedder = SentenceTransformer(config.EMBED_MODEL)
    embeddings = embedder.encode(
        texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False
    )
    dim = int(embeddings.shape[1])

    collection = client.create_collection(
        name=config.COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=embeddings.tolist(),
    )

    print(
        f"📄 {num_pages} pages → ✂️ {len(chunks)} chunks → "
        f"🧠 {len(embeddings)} embeddings (dim {dim}) → 💾 saved to ./{config.CHROMA_DIR}"
    )
    return collection


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest the Mirai Handbook PDF into ChromaDB."
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuild of the ChromaDB collection and embeddings.",
    )
    args = parser.parse_args()
    get_collection(rebuild=args.rebuild)


if __name__ == "__main__":
    main()
