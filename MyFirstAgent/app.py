"""Local documentation Q&A API supporting OpenAI and Ollama.

Run from this directory with: uvicorn app:app --reload
"""

import configparser
import json
import os
import tempfile
import threading
from functools import lru_cache
from pathlib import Path
from typing import Literal
from uuid import uuid4

import numpy as np
import ollama
from docx import Document
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from openai import OpenAI, OpenAIError
from openpyxl import load_workbook
from pydantic import BaseModel, Field
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

CONFIG_PATH = Path(__file__).with_name("configurations.txt")
config = configparser.ConfigParser()
if not config.read(CONFIG_PATH, encoding="utf-8"):
    raise FileNotFoundError(f"Configuration file not found: {CONFIG_PATH}")

dotenv_path = config.get("environment", "dotenv_path")
load_dotenv(dotenv_path or None)
hf_token = os.getenv("HF_TOKEN") or config.get("environment", "hf_token").strip()
if hf_token:
    os.environ["HF_TOKEN"] = hf_token

TEXT_EXTENSIONS = {
    extension.strip().lower()
    for extension in config.get("documents", "text_extensions").split(",")
    if extension.strip()
}
PDF_EXTENSION = config.get("documents", "pdf_extension").strip().lower()
WORD_EXTENSION = config.get("documents", "word_extension").strip().lower()
SPREADSHEET_EXTENSION = config.get("documents", "spreadsheet_extension").strip().lower()
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | {
    PDF_EXTENSION,
    WORD_EXTENSION,
    SPREADSHEET_EXTENSION,
}
CHUNK_SIZE = config.getint("documents", "chunk_size")
CHUNK_OVERLAP = config.getint("documents", "chunk_overlap")
CHUNK_BOUNDARY_RATIO = config.getfloat("documents", "chunk_boundary_ratio")
CHUNK_SEPARATORS = tuple(json.loads(config.get("documents", "chunk_separators")))
TOP_K = config.getint("retrieval", "top_k")
MIN_SIMILARITY = config.getfloat("retrieval", "min_similarity")
MAX_UPLOAD_SIZE_MB = config.getint("uploads", "max_size_mb")
MAX_UPLOAD_SIZE = MAX_UPLOAD_SIZE_MB * 1024 * 1024
DEFAULT_PROVIDER = os.getenv(
    "MODEL_PROVIDER", config.get("application", "default_provider")
).lower()
if DEFAULT_PROVIDER not in {"openai", "ollama"}:
    DEFAULT_PROVIDER = config.get("application", "default_provider").lower()
DEFAULT_MODELS = {
    "openai": os.getenv("OPENAI_MODEL", config.get("models", "openai_default")),
    "ollama": os.getenv("OLLAMA_MODEL", config.get("models", "ollama_default")),
}
OLLAMA_HOST = os.getenv("OLLAMA_HOST", config.get("ollama", "host"))
DEFAULT_DOCS_PATH = os.getenv(
    "DOCS_DIR", config.get("application", "default_docs_path")
)
EMBEDDING_MODEL = config.get("models", "embedding_model")
API_TITLE = config.get("application", "api_title")
OPENAI_MAX_COMPLETION_TOKENS = config.getint("openai", "max_completion_tokens")
OLLAMA_NUM_PREDICT = config.getint("ollama", "num_predict")
OLLAMA_TEMPERATURE = config.getfloat("ollama", "temperature")
SYSTEM_PROMPT = config.get("prompts", "system")

app = FastAPI(title=API_TITLE)
state_lock = threading.Lock()
upload_temp = tempfile.TemporaryDirectory(
    prefix=config.get("application", "temporary_directory_prefix")
)


class Index:
    def __init__(self, chunks: list[str], sources: list[str], vectors: np.ndarray):
        self.chunks = chunks
        self.sources = sources
        self.vectors = vectors


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class Question(BaseModel):
    question: str = Field(min_length=1)
    provider: Literal["openai", "ollama"]
    model: str = Field(min_length=1, max_length=128)
    history: list[ChatTurn] = Field(default_factory=list, max_length=8)


current_index: Index | None = None
current_sources: list[str] = []
current_docs_path = DEFAULT_DOCS_PATH


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL)


def chunk_text(text: str) -> list[str]:
    text = text.strip()
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            min_boundary = start + int(CHUNK_SIZE * CHUNK_BOUNDARY_RATIO)
            boundaries = [
                (text.rfind(separator, min_boundary, end), separator)
                for separator in CHUNK_SEPARATORS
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
    if suffix in TEXT_EXTENSIONS:
        return path.read_text(encoding="utf-8")
    if suffix == PDF_EXTENSION:
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    if suffix == WORD_EXTENSION:
        document = Document(path)
        parts = [paragraph.text for paragraph in document.paragraphs]
        parts.extend(
            "\n".join("\t".join(cell.text for cell in row.cells) for row in table.rows)
            for table in document.tables
        )
        return "\n".join(parts)
    if suffix == SPREADSHEET_EXTENSION:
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


def documents_from_path(raw_path: str) -> list[Path]:
    if not raw_path.strip():
        return []
    path = Path(raw_path).expanduser()
    if not path.exists():
        raise HTTPException(status_code=400, detail=f"Documentation path does not exist: {path}")
    if path.is_file():
        candidates = [path]
    elif path.is_dir():
        candidates = list(path.rglob("*"))
    else:
        raise HTTPException(status_code=400, detail="Documentation path must be a file or folder.")
    return [
        item for item in candidates
        if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS
    ]


def build_index(paths: list[Path]) -> Index:
    chunks: list[str] = []
    sources: list[str] = []
    for path in paths:
        for chunk in chunk_text(read_document(path)):
            chunks.append(chunk)
            sources.append(path.name)
    if not chunks:
        extensions = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"No readable content found. Supported document types: {extensions}.",
        )
    vectors = get_embedder().encode(chunks, normalize_embeddings=True)
    return Index(chunks, sources, np.asarray(vectors))


def retrieve(question: str, index: Index) -> list[tuple[str, str, float]]:
    query_vector = get_embedder().encode([question], normalize_embeddings=True)[0]
    scores = index.vectors @ query_vector
    best = np.argsort(scores)[::-1][:TOP_K]
    return [
        (index.chunks[i], index.sources[i], float(scores[i]))
        for i in best
        if scores[i] >= MIN_SIMILARITY
    ]


@app.post("/configure")
def configure(
    docs_path: str = Form(default=""),
    files: list[UploadFile] | None = File(default=None),
):
    paths = documents_from_path(docs_path)
    uploaded_paths = []
    upload_batch = Path(upload_temp.name) / uuid4().hex
    for position, upload in enumerate(files or []):
        filename = Path((upload.filename or "").replace("\\", "/")).name
        if not filename or Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported document type: {filename or 'unnamed file'}.",
            )
        content = upload.file.read(MAX_UPLOAD_SIZE + 1)
        if len(content) > MAX_UPLOAD_SIZE:
            raise HTTPException(
                status_code=413,
                detail=f"{filename} exceeds the {MAX_UPLOAD_SIZE_MB} MB upload limit.",
            )
        stored_path = upload_batch / str(position) / filename
        stored_path.parent.mkdir(parents=True, exist_ok=True)
        stored_path.write_bytes(content)
        uploaded_paths.append(stored_path)

    all_paths = paths + uploaded_paths
    if not all_paths:
        raise HTTPException(
            status_code=400,
            detail="Provide a documentation file/folder path or upload at least one supported file.",
        )

    new_index = build_index(all_paths)
    source_names = sorted(set(new_index.sources))
    global current_index, current_sources, current_docs_path
    with state_lock:
        current_index = new_index
        current_sources = source_names
        current_docs_path = docs_path.strip()
    return {"chunks_indexed": len(new_index.chunks), "indexed_sources": source_names}


@app.post("/ask")
def ask(body: Question):
    with state_lock:
        index = current_index
    if index is None:
        raise HTTPException(status_code=400, detail="Load documentation before asking a question.")

    recent_history = body.history[-4:]
    retrieval_query = f"Current question: {body.question}"
    if recent_history:
        recent_context = "\n".join(
            f"{turn.role}: {turn.content[:1000]}" for turn in recent_history
        )
        retrieval_query += f"\n\nRecent conversation:\n{recent_context}"
    hits = retrieve(retrieval_query, index)
    if hits:
        context = "\n\n---\n\n".join(
            f"[{source}]\n{text}" for text, source, _ in hits
        )
    else:
        context = "No documentation excerpts were relevant enough to use."
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        *[
            {"role": turn.role, "content": turn.content}
            for turn in body.history
        ],
        {
            "role": "user",
            "content": f"Documentation excerpts:\n\n{context}\n\nQuestion: {body.question}",
        },
    ]

    if body.provider == "openai":
        try:
            response = OpenAI().chat.completions.create(
                model=body.model,
                max_completion_tokens=OPENAI_MAX_COMPLETION_TOKENS,
                messages=messages,
            )
        except OpenAIError as exc:
            raise HTTPException(status_code=503, detail=f"OpenAI request failed: {exc}") from exc
        answer = response.choices[0].message.content or ""
    else:
        try:
            response = ollama.Client(host=OLLAMA_HOST).chat(
                model=body.model,
                options={
                    "num_predict": OLLAMA_NUM_PREDICT,
                    "temperature": OLLAMA_TEMPERATURE,
                },
                messages=messages,
            )
        except (ollama.RequestError, ollama.ResponseError) as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Ollama request failed: {exc}. Check that Ollama is running and the model is available.",
            ) from exc
        answer = response.message.content

    return {
        "answer": answer,
        "sources": sorted({source for _, source, _ in hits}),
    }


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "index.html")


@app.get("/health")
def health():
    with state_lock:
        indexed_count = len(current_index.chunks) if current_index else 0
        sources = current_sources.copy()
        docs_path = current_docs_path
    return {
        "status": "ok",
        "chunks_indexed": indexed_count,
        "indexed_sources": sources,
        "docs_path": docs_path,
        "default_provider": DEFAULT_PROVIDER,
        "models": DEFAULT_MODELS,
    }
