"""Builds the hospital-info vector index (NVIDIA embeddings).

Rebuild it after editing your documents:   python -m src.ingest
The app also calls load_documents() itself when the index is empty
(for example on a fresh free server).
"""
import json
import os
import shutil
import warnings
from pathlib import Path

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

from src.config import DATA_DIR
from src.env import load_env

# hides the harmless "model type is unknown" warning
warnings.filterwarnings("ignore", message=".*type is unknown.*")

load_env()

# New folder + collection name on purpose: the old Ollama vectors have a
# different size and cannot be mixed with NVIDIA vectors.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = PROJECT_ROOT / "chroma_nvidia"
COLLECTION_NAME = "hospital_info"

EMBED_MODEL = os.getenv("NVIDIA_EMBED_MODEL", "nvidia/nemotron-3.5-embed-1b")


def get_embeddings():
    if not os.getenv("NVIDIA_API_KEY"):
        raise RuntimeError("NVIDIA_API_KEY is not set.")
    return NVIDIAEmbeddings(model=EMBED_MODEL, truncate="END")


def split_markdown(path):
    """One chunk per '## ' section, prefixed with the file title."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    title = lines[0].lstrip("# ").strip() if lines else path.stem
    docs = []
    for section in text.split("\n## ")[1:]:
        heading, _, body = section.partition("\n")
        content = f"{title} - {heading.strip()}\n{body.strip()}"
        docs.append(Document(
            page_content=content,
            metadata={"source": path.name, "section": heading.strip()},
        ))
    return docs


def load_documents():
    docs = []
    for md in DATA_DIR.glob("**/*.md"):
        docs.extend(split_markdown(md))

    doctors_file = DATA_DIR / "doctors.json"
    if doctors_file.exists() and doctors_file.stat().st_size > 0:
        for d in json.loads(doctors_file.read_text(encoding="utf-8")):
            text = (
                f"{d['name']} is a {d['specialty']} specialist with "
                f"{d['experience_years']} years of experience. "
                f"Languages: {', '.join(d['languages'])}. "
                f"Consultation fee: Rs. {d['fee']}."
            )
            docs.append(Document(page_content=text, metadata={"source": "doctors.json"}))
    return docs


def main():
    docs = load_documents()
    print(f"Created {len(docs)} chunks")

    if not docs:
        print("No documents found. Check DATA_DIR in src/config.py.")
        return

    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)

    Chroma.from_documents(
        docs,
        get_embeddings(),
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR),
    )
    print("Vector store saved.")


if __name__ == "__main__":
    main()