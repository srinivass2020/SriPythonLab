"""Local documentation Q&A API supporting OpenAI and Ollama.

Run from this directory with: uvicorn app:app --reload
"""

import configparser
import json
import math
import os
import re
import tempfile
import threading
import warnings
import zipfile
from collections import Counter, defaultdict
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
from sentence_transformers import CrossEncoder, SentenceTransformer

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
CHUNK_SIZE_TOKENS = config.getint("documents", "chunk_size_tokens")
CHUNK_OVERLAP_TOKENS = config.getint("documents", "chunk_overlap_tokens")
TOP_K = config.getint("retrieval", "top_k")
MIN_SIMILARITY = config.getfloat("retrieval", "min_similarity")
RETRIEVAL_CANDIDATES = config.getint("retrieval", "candidate_count")
RRF_CONSTANT = config.getfloat("retrieval", "rrf_constant")
DENSE_WEIGHT = config.getfloat("retrieval", "dense_weight")
KEYWORD_WEIGHT = config.getfloat("retrieval", "keyword_weight")
RERANKER_ENABLED = config.getboolean("retrieval", "reranker_enabled")
RERANKER_MODEL = config.get("models", "reranker_model")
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
OLLAMA_NUM_CTX = config.getint("ollama", "num_ctx")
DEFAULT_DOCS_PATH = os.getenv(
    "DOCS_DIR", config.get("application", "default_docs_path")
)
INDEX_CACHE_PATH = Path(
    os.getenv("INDEX_CACHE_PATH", config.get("application", "index_cache_path"))
).expanduser()
EMBEDDING_MODEL = config.get("models", "embedding_model")
QUERY_PREFIX = config.get("models", "query_prefix")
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
    def __init__(
        self,
        chunks: list[str],
        sources: list[str],
        locations: list[str | None],
        vectors: np.ndarray,
        term_frequencies: list[Counter[str]],
        document_frequencies: Counter[str],
        average_chunk_length: float,
    ):
        self.chunks = chunks
        self.sources = sources
        self.locations = locations
        self.vectors = vectors
        self.term_frequencies = term_frequencies
        self.document_frequencies = document_frequencies
        self.average_chunk_length = average_chunk_length


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=12000)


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


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    return CrossEncoder(RERANKER_MODEL)


def _markdown_sections(text: str) -> list[tuple[str, str]]:
    sections = []
    heading_stack: list[str] = []
    current_heading = ""
    current_lines: list[str] = []

    for line in text.splitlines():
        match = re.match(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if match:
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((current_heading, body))
            level = len(match.group(1))
            heading_stack = heading_stack[: level - 1] + [match.group(2).strip()]
            current_heading = " > ".join(heading_stack)
            current_lines = []
        else:
            current_lines.append(line)

    body = "\n".join(current_lines).strip()
    if body:
        sections.append((current_heading, body))
    if not sections and text.strip():
        sections.append(("", text.strip()))
    return sections


def chunk_text(text: str) -> list[str]:
    tokenizer = get_embedder().tokenizer
    chunks: list[str] = []

    for heading, body in _markdown_sections(text):
        prefix = f"{heading}\n" if heading else ""
        content_limit = max(
            1,
            CHUNK_SIZE_TOKENS
            - len(tokenizer.encode(prefix, add_special_tokens=False)),
        )
        sentences = [
            item.strip()
            for item in re.split(r"(?<=[.!?])\s+|\n+", body)
            if item.strip()
        ]
        current: list[str] = []

        def token_count(value: str) -> int:
            return len(tokenizer.encode(value, add_special_tokens=False))

        def emit(parts: list[str]) -> None:
            chunk = f"{prefix}{' '.join(parts)}".strip()
            if chunk:
                chunks.append(chunk)

        for sentence in sentences:
            sentence_tokens = token_count(sentence)
            if sentence_tokens > content_limit:
                token_ids = tokenizer.encode(sentence, add_special_tokens=False)
                split_step = max(1, content_limit - CHUNK_OVERLAP_TOKENS)
                sentence_parts = [
                    tokenizer.decode(
                        token_ids[start : start + content_limit],
                        skip_special_tokens=True,
                    ).strip()
                    for start in range(0, len(token_ids), split_step)
                ]
            else:
                sentence_parts = [sentence]

            for part in sentence_parts:
                candidate = current + [part]
                if current and token_count(prefix + " ".join(candidate)) > CHUNK_SIZE_TOKENS:
                    emit(current)
                    overlap: list[str] = []
                    for previous in reversed(current):
                        candidate_overlap = [previous] + overlap
                        if token_count(" ".join(candidate_overlap)) > CHUNK_OVERLAP_TOKENS:
                            break
                        overlap = candidate_overlap
                    current = overlap
                current.append(part)

        if current:
            emit(current)

    return chunks


def read_document(path: Path) -> list[tuple[str, str | None]]:
    suffix = path.suffix.lower()
    if suffix in TEXT_EXTENSIONS:
        return [(path.read_text(encoding="utf-8"), None)]
    if suffix == PDF_EXTENSION:
        return [
            (page.extract_text() or "", f"page {page_number}")
            for page_number, page in enumerate(PdfReader(path).pages, start=1)
        ]
    if suffix == WORD_EXTENSION:
        document = Document(path)
        parts = [paragraph.text for paragraph in document.paragraphs]
        parts.extend(
            "\n".join("\t".join(cell.text for cell in row.cells) for row in table.rows)
            for table in document.tables
        )
        return [("\n".join(parts), None)]
    if suffix == SPREADSHEET_EXTENSION:
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            sheets: list[tuple[str, str | None]] = []
            for sheet in workbook.worksheets:
                rows = [
                    "\t".join("" if value is None else str(value) for value in row)
                    for row in sheet.iter_rows(values_only=True)
                ]
                sheets.append(
                    (f"Sheet: {sheet.title}\n" + "\n".join(rows), f"sheet {sheet.title}")
                )
            return sheets
        finally:
            workbook.close()
    return []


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
    locations: list[str | None] = []
    for path in paths:
        for text, location in read_document(path):
            for chunk in chunk_text(text):
                chunks.append(chunk)
                sources.append(path.name)
                locations.append(location)
    if not chunks:
        extensions = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"No readable content found. Supported document types: {extensions}.",
        )
    vectors = get_embedder().encode(chunks, normalize_embeddings=True)
    term_frequencies = [
        Counter(re.findall(r"[a-z0-9][a-z0-9_.:/-]*", chunk.lower()))
        for chunk in chunks
    ]
    document_frequencies: Counter[str] = Counter()
    for terms in term_frequencies:
        document_frequencies.update(terms.keys())
    average_chunk_length = (
        sum(sum(terms.values()) for terms in term_frequencies) / len(chunks)
    )
    return Index(
        chunks,
        sources,
        locations,
        np.asarray(vectors),
        term_frequencies,
        document_frequencies,
        average_chunk_length,
    )


def _save_persisted_index(index: Index, docs_path: str) -> None:
    metadata = {
        "format_version": 1,
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size_tokens": CHUNK_SIZE_TOKENS,
        "chunk_overlap_tokens": CHUNK_OVERLAP_TOKENS,
        "chunks": index.chunks,
        "sources": index.sources,
        "locations": index.locations,
        "term_frequencies": [dict(terms) for terms in index.term_frequencies],
        "document_frequencies": dict(index.document_frequencies),
        "average_chunk_length": index.average_chunk_length,
        "docs_path": docs_path,
    }

    INDEX_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=INDEX_CACHE_PATH.parent,
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            np.savez_compressed(
                temporary_file,
                vectors=index.vectors,
                metadata=np.asarray(json.dumps(metadata, separators=(",", ":"))),
            )
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, INDEX_CACHE_PATH)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _load_persisted_index() -> tuple[Index, str]:
    with np.load(INDEX_CACHE_PATH, allow_pickle=False) as persisted:
        metadata = json.loads(str(persisted["metadata"].item()))
        vectors = persisted["vectors"].copy()

    if not isinstance(metadata, dict):
        raise ValueError("Index metadata must be a JSON object.")
    if (
        metadata.get("format_version") != 1
        or metadata.get("embedding_model") != EMBEDDING_MODEL
        or metadata.get("chunk_size_tokens") != CHUNK_SIZE_TOKENS
        or metadata.get("chunk_overlap_tokens") != CHUNK_OVERLAP_TOKENS
    ):
        raise ValueError("Index settings no longer match the current configuration.")

    chunks = metadata["chunks"]
    sources = metadata["sources"]
    locations = metadata["locations"]
    term_frequencies = [
        Counter({term: int(count) for term, count in terms.items()})
        for terms in metadata["term_frequencies"]
    ]
    document_frequencies = Counter(
        {term: int(count) for term, count in metadata["document_frequencies"].items()}
    )
    index_size = len(chunks)
    if (
        not index_size
        or vectors.ndim != 2
        or vectors.shape[0] != index_size
        or len(sources) != index_size
        or len(locations) != index_size
        or len(term_frequencies) != index_size
    ):
        raise ValueError("Persisted index data is incomplete or inconsistent.")

    return (
        Index(
            chunks,
            sources,
            locations,
            vectors,
            term_frequencies,
            document_frequencies,
            float(metadata["average_chunk_length"]),
        ),
        str(metadata.get("docs_path", "")),
    )


@app.on_event("startup")
def restore_persisted_index() -> None:
    global current_index, current_sources, current_docs_path
    if not INDEX_CACHE_PATH.exists():
        return
    try:
        index, docs_path = _load_persisted_index()
    except (
        EOFError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
        zipfile.BadZipFile,
    ) as exc:
        warnings.warn(
            f"Could not restore the document index from {INDEX_CACHE_PATH}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return

    with state_lock:
        current_index = index
        current_sources = sorted(set(index.sources))
        current_docs_path = docs_path


def _bm25_scores(question: str, index: Index) -> np.ndarray:
    query_terms = set(re.findall(r"[a-z0-9][a-z0-9_.:/-]*", question.lower()))
    scores = np.zeros(len(index.chunks), dtype=float)
    total_chunks = len(index.chunks)
    average_length = max(index.average_chunk_length, 1)

    for chunk_number, terms in enumerate(index.term_frequencies):
        chunk_length = sum(terms.values())
        for term in query_terms:
            frequency = terms.get(term, 0)
            if not frequency:
                continue
            document_frequency = index.document_frequencies[term]
            inverse_frequency = math.log(
                1 + (total_chunks - document_frequency + 0.5) / (document_frequency + 0.5)
            )
            denominator = frequency + 1.5 * (
                1 - 0.75 + 0.75 * chunk_length / average_length
            )
            scores[chunk_number] += inverse_frequency * frequency * 2.5 / denominator
    return scores


def retrieve(question: str, index: Index) -> list[tuple[str, str, str | None, float]]:
    query_text = f"{QUERY_PREFIX} {question}" if QUERY_PREFIX else question
    query_vector = get_embedder().encode([query_text], normalize_embeddings=True)[0]
    scores = index.vectors @ query_vector
    keyword_scores = _bm25_scores(question, index)
    candidate_count = min(len(index.chunks), max(TOP_K, RETRIEVAL_CANDIDATES))
    dense_candidates = np.argsort(scores)[::-1][:candidate_count]
    keyword_candidates = sorted(
        (i for i, score in enumerate(keyword_scores) if score > 0),
        key=lambda i: keyword_scores[i],
        reverse=True,
    )[:candidate_count]

    fused_scores: defaultdict[int, float] = defaultdict(float)
    for rank, chunk_number in enumerate(dense_candidates, start=1):
        fused_scores[int(chunk_number)] += DENSE_WEIGHT / (RRF_CONSTANT + rank)
    for rank, chunk_number in enumerate(keyword_candidates, start=1):
        fused_scores[chunk_number] += KEYWORD_WEIGHT / (RRF_CONSTANT + rank)

    candidates = [
        chunk_number
        for chunk_number, _ in sorted(
            fused_scores.items(), key=lambda item: item[1], reverse=True
        )
        if scores[chunk_number] >= MIN_SIMILARITY
        or keyword_scores[chunk_number] > 0
    ][:candidate_count]

    if RERANKER_ENABLED and candidates:
        reranker = get_reranker()
        rerank_scores = reranker.predict(
            [[question, index.chunks[chunk_number]] for chunk_number in candidates],
            show_progress_bar=False,
        )
        candidates = [
            chunk_number
            for chunk_number, _ in sorted(
                zip(candidates, rerank_scores),
                key=lambda item: item[1],
                reverse=True,
            )
        ]

    explicit_source_chunks = []
    question_lower = question.casefold()
    for source in dict.fromkeys(index.sources):
        if Path(source).name.casefold() not in question_lower:
            continue
        source_chunks = [
            i for i, chunk_source in enumerate(index.sources) if chunk_source == source
        ]
        if len(source_chunks) > candidate_count:
            source_chunks = sorted(
                source_chunks,
                key=lambda i: (
                    fused_scores.get(i, 0.0),
                    float(scores[i]),
                    float(keyword_scores[i]),
                ),
                reverse=True,
            )[:candidate_count]
        explicit_source_chunks.extend(source_chunks)

    explicit_page_chunks = []
    page_numbers = {
        int(match.group(1))
        for match in re.finditer(r"\bpage\s+(\d+)\b", question, re.IGNORECASE)
    }
    for page_number in page_numbers:
        page_chunks_by_source: defaultdict[str, list[int]] = defaultdict(list)
        for chunk_number, (source, location) in enumerate(
            zip(index.sources, index.locations)
        ):
            if (
                source.lower().endswith(PDF_EXTENSION)
                and location
                and location.casefold() == f"page {page_number}"
            ):
                page_chunks_by_source[source].append(chunk_number)

        if not page_chunks_by_source:
            continue

        named_pdf_sources = [
            source
            for source in page_chunks_by_source
            if Path(source).name.casefold() in question_lower
        ]
        selected_pdf_source = (
            named_pdf_sources[0]
            if named_pdf_sources
            else max(
                page_chunks_by_source,
                key=lambda source: max(
                    (float(scores[i]), float(keyword_scores[i]))
                    for i in page_chunks_by_source[source]
                ),
            )
        )
        explicit_page_chunks.extend(page_chunks_by_source[selected_pdf_source])

    ordered_candidates = []
    seen_candidates = set()
    for chunk_number in (
        *explicit_source_chunks,
        *explicit_page_chunks,
        *candidates[:TOP_K],
    ):
        if chunk_number not in seen_candidates:
            ordered_candidates.append(chunk_number)
            seen_candidates.add(chunk_number)

    return [
        (
            index.chunks[i],
            index.sources[i],
            index.locations[i],
            float(scores[i]),
        )
        for i in ordered_candidates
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
    _save_persisted_index(new_index, docs_path.strip())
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
            f"[{source}{f', {location}' if location else ''}]\n{text}"
            for text, source, location, _ in hits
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
        choice = response.choices[0]
        answer = choice.message.content or ""
        empty_answer_detail = (
            f"OpenAI returned no answer text (finish reason: {choice.finish_reason})."
        )
        if choice.finish_reason == "length":
            empty_answer_detail += " Increase [openai].max_completion_tokens."
    else:
        try:
            response = ollama.Client(host=OLLAMA_HOST).chat(
                model=body.model,
                options={
                    "num_ctx": OLLAMA_NUM_CTX,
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
        empty_answer_detail = (
            f"Ollama returned no answer text (finish reason: {response.done_reason or 'unknown'})."
        )
        if response.done_reason == "length":
            empty_answer_detail += " Increase [ollama].num_predict."

    if not answer.strip():
        raise HTTPException(
            status_code=502,

            detail=empty_answer_detail,
        )

    return {
        "answer": answer,
        "sources": sorted({source for _, source, _, _ in hits}),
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
