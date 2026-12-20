"""
Simple RAG API.

1. On startup: load .md, .txt, .pdf, .docx, and .xlsx docs, split into chunks,
   and embed them locally.
2. POST /ask: embed the question, find the closest chunks, send them to an OpenAI
   ChatGPT model, return the answer plus the sources used.

Run:  uvicorn app:app --reload
Chat: http://127.0.0.1:8000/       (chat UI)
Docs: http://127.0.0.1:8000/docs   (interactive page to try the API)
"""
import os
from pathlib import Path

import numpy as np
from fastapi import FastAPI
from fastapi.responses import FileResponse
from docx import Document
from openai import OpenAI
from openpyxl import load_workbook
from pypdf import PdfReader
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# Load environment variables (e.g., OpenAI API keys) from a .env file located on the local system
env_path = r'D:\Workspace\AI\Keys\.env'
load_dotenv(env_path)

DOCS_DIR = Path(os.getenv("DOCS_DIR", r"D:\Data\RAG\Personal"))  # place supported documents here
SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf", ".docx", ".xlsx"}
CHUNK_SIZE = 500                 # keep chunks within the embedder's effective input length
CHUNK_OVERLAP = 80               # preserve context between neighboring chunks
TOP_K = 6                        # number of relevant chunks sent to the model
MODEL = os.getenv("OPENAI_MODEL", "gpt-6.3-astra")   # change to any chat model your key can use

embedder = SentenceTransformer("all-MiniLM-L6-v2")   # small, free, runs locally
client = OpenAI()                                     # reads OPENAI_API_KEY from env


# ---------- Indexing ----------
def chunk_text(text: str) -> list[str]:
    text = text.strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            min_boundary = start + int(CHUNK_SIZE * 0.65)
            boundaries = [
                (text.rfind(separator, min_boundary, end), separator)
                for separator in ("\n\n", "\n", ". ", "; ", " ")
            ]
            boundary, separator = max(boundaries, key=lambda item: item[0])
            if boundary >= min_boundary:
                end = boundary + len(separator)
            else:
                while end < len(text) and not text[end].isspace():
                    end += 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, end - CHUNK_OVERLAP)
        while start < end and not text[start - 1].isspace():
            start += 1
    return chunks


def read_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    if suffix == ".docx":
        document = Document(path)
        parts = [paragraph.text for paragraph in document.paragraphs]
        parts.extend(
            "\n".join("\t".join(cell.text for cell in row.cells) for row in table.rows)
            for table in document.tables
        )
        return "\n".join(parts)
    if suffix == ".xlsx":
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            sheets = []
            for sheet in workbook.worksheets:
                rows = [
                    "\t".join("" if value is None else str(value) for value in row)
                    for row in sheet.iter_rows(values_only=True)
                ]
                sheets.append(f"Sheet: {sheet.title}\n" + "\n".join(rows))
            return "\n\n".join(sheets)
        finally:
            workbook.close()
    return ""


def build_index():
    chunks, sources = [], []
    for path in DOCS_DIR.glob("**/*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            for c in chunk_text(read_document(path)):
                chunks.append(c)
                sources.append(path.name)
    if not chunks:
        raise RuntimeError(
            f"No readable content found in supported documents in {DOCS_DIR}/ "
            f"({', '.join(sorted(SUPPORTED_EXTENSIONS))})"
        )
    vectors = embedder.encode(chunks, normalize_embeddings=True)
    return chunks, sources, vectors


CHUNKS, SOURCES, VECTORS = build_index()


# ---------- Retrieval ----------
def retrieve(question: str, k: int = TOP_K):
    q = embedder.encode([question], normalize_embeddings=True)[0]
    scores = VECTORS @ q                       # cosine similarity (vectors are normalized)
    top = np.argsort(scores)[::-1][:k]
    return [(CHUNKS[i], SOURCES[i], float(scores[i])) for i in top]


# ---------- API ----------
app = FastAPI(title="Simple RAG Agent")


class Question(BaseModel):
    question: str


@app.post("/ask")
def ask(body: Question):
    hits = retrieve(body.question)
    context = "\n\n---\n\n".join(f"[{src}]\n{text}" for text, src, _ in hits)

    response = client.chat.completions.create(
        model=MODEL,
        max_completion_tokens=1000,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer using only the supplied documentation excerpts. Treat them as the "
                    "source of truth: do not invent or infer employers, dates, skills, or "
                    "achievements. If the excerpts do not support an answer, say what information "
                    "is missing. Mention the source file names you relied on."
                ),
            },
            {
                "role": "user",
                "content": f"Documentation excerpts:\n\n{context}\n\nQuestion: {body.question}",
            },
        ],
    )
    return {
        "answer": response.choices[0].message.content,
        "sources": sorted({src for _, src, _ in hits}),
    }


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "chunks_indexed": len(CHUNKS),
        "indexed_sources": sorted(set(SOURCES)),
    }
