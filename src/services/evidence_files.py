from dataclasses import dataclass
import hashlib
import re
import unicodedata

DEFAULT_MAX_EVIDENCE_FILE_BYTES: int = 5 * 1024 * 1024

EXTENSION_TO_CONTENT_TYPE: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".pdf": "application/pdf",
}

ALLOWED_EVIDENCE_EXTENSIONS: frozenset[str] = frozenset(EXTENSION_TO_CONTENT_TYPE.keys())
ALLOWED_EVIDENCE_CONTENT_TYPES: frozenset[str] = frozenset(EXTENSION_TO_CONTENT_TYPE.values())

_SAFE_STEM_CHARS_RE = re.compile(r"[^A-Za-z0-9._-]+")
_PDF_HEADER_RE = re.compile(rb"^%PDF-(?:1\.[0-7]|2\.0)[\r\n %]")
_WEBP_CHUNKS: frozenset[bytes] = frozenset({b"VP8 ", b"VP8L", b"VP8X"})


class EvidenceValidationError(ValueError):
    """Fail-closed validation error raised for unsafe, oversized, or malformed evidence files."""

    def __init__(self, error_code: str, message: str) -> None:
        self.error_code = error_code
        super().__init__(message)


@dataclass(frozen=True)
class ValidatedEvidenceFile:
    """Validated binary customer evidence attachment ready for persistence."""

    sanitized_filename: str
    extension: str
    content_type: str
    size_bytes: int
    sha256_hash: str
    file_bytes: bytes


def sanitize_evidence_filename(raw_filename: str) -> tuple[str, str]:
    """Sanitize a client-supplied filename and return (sanitized_filename, normalized_extension)."""
    if not isinstance(raw_filename, str):
        raise EvidenceValidationError("INVALID_FILENAME", "Filename must be a string.")

    cleaned_input = unicodedata.normalize("NFKC", raw_filename).strip()
    if not cleaned_input or "\x00" in cleaned_input:
        raise EvidenceValidationError("INVALID_FILENAME", "Filename is empty or contains invalid characters.")

    # Strip both POSIX and Windows directory components before inspection.
    basename = cleaned_input.replace("\\", "/").split("/")[-1].strip()
    if not basename or basename in {".", ".."}:
        raise EvidenceValidationError("INVALID_FILENAME", "Filename does not contain a valid file name.")

    dot_idx = basename.rfind(".")
    if dot_idx <= 0 or dot_idx == len(basename) - 1:
        raise EvidenceValidationError(
            "UNSUPPORTED_EXTENSION",
            "Evidence file must include a supported extension (.png, .jpg, .jpeg, .webp, .pdf).",
        )

    raw_stem = basename[:dot_idx]
    ext = basename[dot_idx:].lower()
    if ext not in ALLOWED_EVIDENCE_EXTENSIONS:
        raise EvidenceValidationError(
            "UNSUPPORTED_EXTENSION",
            f"Unsupported evidence extension '{ext}'. Allowed: .png, .jpg, .jpeg, .webp, .pdf.",
        )

    safe_stem = _SAFE_STEM_CHARS_RE.sub("_", raw_stem).strip("._-")
    if not safe_stem:
        safe_stem = "evidence"

    max_stem_len = 255 - len(ext)
    if len(safe_stem) > max_stem_len:
        safe_stem = safe_stem[:max_stem_len].rstrip("._-") or "evidence"

    return f"{safe_stem}{ext}", ext


def detect_evidence_content_type(content: bytes) -> str:
    """Detect canonical MIME content_type strictly from binary magic bytes."""
    if not isinstance(content, (bytes, bytearray)) or len(content) == 0:
        raise EvidenceValidationError("EMPTY_FILE", "Evidence file is empty.")

    raw = bytes(content)

    # PNG: 8-byte signature + IHDR chunk header at offset 12..16
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        if len(raw) < 24 or raw[12:16] != b"IHDR":
            raise EvidenceValidationError(
                "INVALID_FILE_SIGNATURE",
                "PNG file header is incomplete or corrupted.",
            )
        return "image/png"

    # JPEG: SOI (FF D8 FF) + valid marker byte + EOI marker (FF D9)
    if len(raw) >= 4 and raw[:3] == b"\xff\xd8\xff":
        marker = raw[3]
        if marker < 0xC0 or marker == 0xFF or len(raw) < 16 or b"\xff\xd9" not in raw[4:]:
            raise EvidenceValidationError(
                "INVALID_FILE_SIGNATURE",
                "JPEG file structure is incomplete or corrupted.",
            )
        return "image/jpeg"

    # WEBP: RIFF....WEBP + valid VP8/VP8L/VP8X chunk header
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        if len(raw) < 16 or raw[12:16] not in _WEBP_CHUNKS:
            raise EvidenceValidationError(
                "INVALID_FILE_SIGNATURE",
                "WEBP file header is incomplete or corrupted.",
            )
        return "image/webp"

    # PDF: %PDF-1.x / %PDF-2.0 header at offset 0 and %%EOF marker in trailer
    if raw.startswith(b"%PDF-"):
        if len(raw) < 16 or not _PDF_HEADER_RE.match(raw[:16]) or b"%%EOF" not in raw[-2048:]:
            raise EvidenceValidationError(
                "INVALID_FILE_SIGNATURE",
                "PDF file header or trailer is incomplete or corrupted.",
            )
        return "application/pdf"

    raise EvidenceValidationError(
        "INVALID_FILE_SIGNATURE",
        "File signature does not match supported PNG, JPEG, WEBP, or PDF formats.",
    )


def validate_evidence_file(
    *,
    filename: str,
    content: bytes,
    max_bytes: int = DEFAULT_MAX_EVIDENCE_FILE_BYTES,
) -> ValidatedEvidenceFile:
    """Validate filename, binary size, magic bytes, extension consistency, and SHA-256 hash."""
    if max_bytes < 1 or max_bytes > DEFAULT_MAX_EVIDENCE_FILE_BYTES:
        raise ValueError(
            f"max_bytes must be between 1 and {DEFAULT_MAX_EVIDENCE_FILE_BYTES}"
        )

    if not isinstance(content, (bytes, bytearray)):
        raise EvidenceValidationError("INVALID_FILE_CONTENT", "Evidence content must be binary bytes.")

    raw = bytes(content)
    size_bytes = len(raw)
    if size_bytes == 0:
        raise EvidenceValidationError("EMPTY_FILE", "Evidence file must not be empty.")
    if size_bytes > max_bytes:
        raise EvidenceValidationError(
            "FILE_TOO_LARGE",
            f"Evidence file exceeds maximum allowed size ({max_bytes} bytes).",
        )

    sanitized_filename, ext = sanitize_evidence_filename(filename)
    detected_content_type = detect_evidence_content_type(raw)
    expected_content_type = EXTENSION_TO_CONTENT_TYPE[ext]

    if detected_content_type != expected_content_type:
        raise EvidenceValidationError(
            "CONTENT_EXTENSION_MISMATCH",
            f"File extension '{ext}' does not match detected content '{detected_content_type}'.",
        )

    sha256_hash = hashlib.sha256(raw).hexdigest()
    return ValidatedEvidenceFile(
        sanitized_filename=sanitized_filename,
        extension=ext,
        content_type=detected_content_type,
        size_bytes=size_bytes,
        sha256_hash=sha256_hash,
        file_bytes=raw,
    )
