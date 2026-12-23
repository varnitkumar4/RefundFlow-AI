import hashlib
import re
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

from src.rag.document_loader import PolicyDocument
from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 120

_HEADING_PATTERN = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_HRULE_PATTERN = re.compile(r"^\s*[-*_]{3,}\s*$")


class PolicyChunk(BaseModel):
    """Deterministic chunk extracted from a policy document with preserved metadata."""

    chunk_id: str
    content: str
    source_filename: str
    policy_id: str | None = None
    version: str | None = None
    effective_date: str | None = None
    document_title: str | None = None
    section_title: str
    heading_hierarchy: list[str] = Field(default_factory=list)
    chunk_index: int
    section_chunk_index: int
    char_count: int
    metadata: dict[str, Any] = Field(default_factory=dict)


@dataclass
class _MarkdownSection:
    heading_hierarchy: list[str]
    section_title: str
    text: str


def _parse_markdown_sections(document: PolicyDocument) -> list[_MarkdownSection]:
    lines = document.content.split("\n")
    heading_stack: list[tuple[int, str]] = []
    pending_heading_lines: list[str] = []
    body_lines: list[str] = []
    sections: list[_MarkdownSection] = []
    in_code_fence = False

    def _current_hierarchy() -> list[str]:
        return [title for _lvl, title in heading_stack]

    def _flush_section() -> None:
        nonlocal pending_heading_lines, body_lines
        meaningful_body = [
            line for line in body_lines if line.strip() and not _HRULE_PATTERN.match(line)
        ]
        if not meaningful_body:
            body_lines = []
            return

        combined_lines = [*pending_heading_lines, *body_lines]
        # Strip leading/trailing blank lines or decorative horizontal rules
        while combined_lines and (
            not combined_lines[0].strip() or _HRULE_PATTERN.match(combined_lines[0])
        ):
            combined_lines.pop(0)
        while combined_lines and (
            not combined_lines[-1].strip() or _HRULE_PATTERN.match(combined_lines[-1])
        ):
            combined_lines.pop()

        section_text = "\n".join(combined_lines).strip()
        if section_text:
            hierarchy = _current_hierarchy()
            section_title = (
                hierarchy[-1]
                if hierarchy
                else (document.title or document.source_filename)
            )
            sections.append(
                _MarkdownSection(
                    heading_hierarchy=hierarchy,
                    section_title=section_title,
                    text=section_text,
                )
            )

        pending_heading_lines = []
        body_lines = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            body_lines.append(line)
            continue

        heading_match = None if in_code_fence else _HEADING_PATTERN.match(line)
        if heading_match:
            _flush_section()
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            heading_stack = [(lvl, t) for lvl, t in heading_stack if lvl < level]
            heading_stack.append((level, title))
            pending_heading_lines.append(line.strip())
            continue

        body_lines.append(line)

    _flush_section()

    # Fallback if a document only contained heading lines with no body text
    if not sections and pending_heading_lines:
        hierarchy = _current_hierarchy()
        sections.append(
            _MarkdownSection(
                heading_hierarchy=hierarchy,
                section_title=hierarchy[-1]
                if hierarchy
                else (document.title or document.source_filename),
                text="\n".join(pending_heading_lines).strip(),
            )
        )

    return sections


def _split_oversized_unit(unit: str, chunk_size: int) -> list[tuple[str, str]]:
    """Split a single text block that exceeds chunk_size into (piece, join_sep) tuples."""

    if len(unit) <= chunk_size:
        return [(unit, "\n\n")]

    # First try splitting by single newlines
    line_parts = [part.strip() for part in unit.split("\n") if part.strip()]
    if len(line_parts) > 1 and all(len(p) <= chunk_size for p in line_parts):
        return [(p, "\n") for p in line_parts]

    # Split long lines by words, and hard-slice only single tokens exceeding chunk_size
    pieces: list[tuple[str, str]] = []
    for line in line_parts or [unit]:
        if len(line) <= chunk_size:
            pieces.append((line, "\n"))
            continue

        words = line.split(" ")
        current = ""
        for word in words:
            if not word:
                continue
            if len(word) > chunk_size:
                if current:
                    pieces.append((current, "\n"))
                    current = ""
                for idx in range(0, len(word), chunk_size):
                    pieces.append((word[idx : idx + chunk_size], ""))
                continue

            candidate = f"{current} {word}".strip() if current else word
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                pieces.append((current, " "))
                current = word

        if current:
            pieces.append((current, "\n"))

    return pieces


def _extract_overlap(text: str, max_overlap: int) -> str:
    if max_overlap <= 0 or not text:
        return ""
    if len(text) <= max_overlap:
        return text

    tail = text[-max_overlap:]
    # Snap forward to a whitespace boundary when available so words stay intact
    first_space = tail.find(" ")
    first_newline = tail.find("\n")
    candidates = [idx for idx in (first_space, first_newline) if 0 <= idx < len(tail) - 1]
    if candidates:
        snap = min(candidates)
        snapped = tail[snap + 1 :].strip()
        if snapped:
            return snapped
    return tail.strip()


def _split_section_text(
    section_text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    if len(section_text) <= chunk_size:
        return [section_text]

    raw_paragraphs = [p.strip() for p in re.split(r"\n{2,}", section_text) if p.strip()]
    units: list[tuple[str, str]] = []
    for para in raw_paragraphs:
        units.extend(_split_oversized_unit(para, chunk_size))

    chunks: list[str] = []
    current_text = ""

    for unit_text, join_sep in units:
        if not current_text:
            current_text = unit_text
            continue

        sep = join_sep if join_sep else "\n"
        candidate = f"{current_text}{sep}{unit_text}"
        if len(candidate) <= chunk_size:
            current_text = candidate
            continue

        chunks.append(current_text)

        overlap_text = _extract_overlap(current_text, chunk_overlap)
        if overlap_text:
            max_allowed_overlap = chunk_size - len(unit_text) - len(sep)
            if max_allowed_overlap <= 0:
                overlap_text = ""
            elif len(overlap_text) > max_allowed_overlap:
                overlap_text = _extract_overlap(overlap_text, max_allowed_overlap)
                if len(overlap_text) > max_allowed_overlap:
                    overlap_text = overlap_text[-max_allowed_overlap:].strip()

        current_text = (
            f"{overlap_text}{sep}{unit_text}" if overlap_text else unit_text
        )

    if current_text and (not chunks or current_text != chunks[-1]):
        chunks.append(current_text)

    return chunks


def _build_deterministic_chunk_id(
    document: PolicyDocument,
    chunk_index: int,
    heading_hierarchy: list[str],
    content: str,
) -> str:
    prefix = (document.policy_id or document.source_filename).strip()
    heading_path = " > ".join(heading_hierarchy)
    digest = hashlib.sha256(
        f"{document.source_filename}::{chunk_index}::{heading_path}::{content}".encode("utf-8")
    ).hexdigest()[:16]
    return f"{prefix}_c{chunk_index:03d}_{digest}"


def chunk_policy_document(
    document: PolicyDocument,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[PolicyChunk]:
    """Split a loaded PolicyDocument into header-aware deterministic PolicyChunks."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be non-negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be strictly less than chunk_size")
    if not document.content.strip():
        raise ValueError(f"Policy document '{document.source_filename}' is empty")

    sections = _parse_markdown_sections(document)
    if not sections:
        raise ValueError(
            f"No chunkable policy content found in '{document.source_filename}'"
        )

    result_chunks: list[PolicyChunk] = []
    global_index = 0

    for section in sections:
        split_texts = _split_section_text(
            section.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for sec_idx, text_piece in enumerate(split_texts):
            cleaned_piece = text_piece.strip()
            if not cleaned_piece:
                continue

            chunk_id = _build_deterministic_chunk_id(
                document=document,
                chunk_index=global_index,
                heading_hierarchy=section.heading_hierarchy,
                content=cleaned_piece,
            )
            heading_path = " > ".join(section.heading_hierarchy)
            metadata: dict[str, Any] = {
                "chunk_id": chunk_id,
                "source_filename": document.source_filename,
                "section_title": section.section_title,
                "heading_path": heading_path,
                "chunk_index": global_index,
                "section_chunk_index": sec_idx,
                "char_count": len(cleaned_piece),
            }
            if document.policy_id is not None:
                metadata["policy_id"] = document.policy_id
            if document.version is not None:
                metadata["version"] = document.version
            if document.effective_date is not None:
                metadata["effective_date"] = document.effective_date
            if document.title is not None:
                metadata["document_title"] = document.title

            result_chunks.append(
                PolicyChunk(
                    chunk_id=chunk_id,
                    content=cleaned_piece,
                    source_filename=document.source_filename,
                    policy_id=document.policy_id,
                    version=document.version,
                    effective_date=document.effective_date,
                    document_title=document.title,
                    section_title=section.section_title,
                    heading_hierarchy=list(section.heading_hierarchy),
                    chunk_index=global_index,
                    section_chunk_index=sec_idx,
                    char_count=len(cleaned_piece),
                    metadata=metadata,
                )
            )
            global_index += 1

    logger.info(
        "Chunked '%s' into %d chunk(s) (chunk_size=%d, chunk_overlap=%d)",
        document.source_filename,
        len(result_chunks),
        chunk_size,
        chunk_overlap,
    )
    return result_chunks


def chunk_policy_documents(
    documents: list[PolicyDocument],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[PolicyChunk]:
    """Chunk a collection of PolicyDocuments deterministically."""

    all_chunks: list[PolicyChunk] = []
    for document in documents:
        all_chunks.extend(
            chunk_policy_document(
                document,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return all_chunks
