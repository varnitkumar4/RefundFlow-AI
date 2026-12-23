import re
from pathlib import Path

from pydantic import BaseModel, Field

from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_POLICIES_DIR = Path("data") / "policies"
SUPPORTED_POLICY_EXTENSIONS = frozenset({".md", ".txt"})

_TITLE_PATTERN = re.compile(r"^\s*#\s+(.+?)\s*$", re.MULTILINE)
_POLICY_ID_PATTERN = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*\*)?Policy\s+ID\s*:?(?:\*\*)?\s*`?([^`\r\n]+?)`?\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_VERSION_PATTERN = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*\*)?Version\s*:?(?:\*\*)?\s*`?([^`\r\n]+?)`?\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_EFFECTIVE_DATE_PATTERN = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*\*)?Effective\s+Date\s*:?(?:\*\*)?\s*`?([^`\r\n]+?)`?\s*$",
    re.IGNORECASE | re.MULTILINE,
)


class PolicyDocument(BaseModel):
    """Loaded refund policy document with extracted governance metadata."""

    source_filename: str
    source_path: str
    file_extension: str
    content: str
    title: str | None = None
    policy_id: str | None = None
    version: str | None = None
    effective_date: str | None = None
    metadata: dict[str, str] = Field(default_factory=dict)


def _extract_field(pattern: re.Pattern[str], text: str) -> str | None:
    match = pattern.search(text)
    if not match:
        return None
    cleaned = match.group(1).strip().strip("`").strip("*").strip()
    return cleaned or None


def load_policy_document(file_path: str | Path) -> PolicyDocument:
    """Load and validate a single .md or .txt policy document with metadata extraction."""

    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Policy document does not exist: {path}")
    if not path.is_file():
        raise IsADirectoryError(f"Policy path is not a file: {path}")

    extension = path.suffix.lower()
    if extension not in SUPPORTED_POLICY_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_POLICY_EXTENSIONS))
        raise ValueError(
            f"Unsupported policy file extension '{extension}' for '{path.name}'. Supported: {supported}"
        )

    try:
        raw_content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        logger.exception("Failed to read policy document '%s'", path)
        raise ValueError(f"Unable to read policy document '{path.name}': {exc}") from exc

    normalized_content = raw_content.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized_content.strip():
        raise ValueError(f"Policy document '{path.name}' is empty")

    title = _extract_field(_TITLE_PATTERN, normalized_content)
    policy_id = _extract_field(_POLICY_ID_PATTERN, normalized_content)
    version = _extract_field(_VERSION_PATTERN, normalized_content)
    effective_date = _extract_field(_EFFECTIVE_DATE_PATTERN, normalized_content)

    metadata: dict[str, str] = {
        "source_filename": path.name,
        "file_extension": extension,
    }
    if title is not None:
        metadata["title"] = title
    if policy_id is not None:
        metadata["policy_id"] = policy_id
    if version is not None:
        metadata["version"] = version
    if effective_date is not None:
        metadata["effective_date"] = effective_date

    logger.info(
        "Loaded policy document '%s' (policy_id=%s, version=%s)",
        path.name,
        policy_id,
        version,
    )
    return PolicyDocument(
        source_filename=path.name,
        source_path=str(path),
        file_extension=extension,
        content=normalized_content,
        title=title,
        policy_id=policy_id,
        version=version,
        effective_date=effective_date,
        metadata=metadata,
    )


def load_policy_documents(
    policy_dir: str | Path = DEFAULT_POLICIES_DIR,
) -> list[PolicyDocument]:
    """Load all supported (.md, .txt) policy documents from a directory deterministically."""

    directory = Path(policy_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Policy directory does not exist: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"Policy path is not a directory: {directory}")

    documents: list[PolicyDocument] = []
    entries = sorted(directory.iterdir(), key=lambda p: p.name.lower())

    for entry in entries:
        if not entry.is_file():
            continue
        extension = entry.suffix.lower()
        if extension not in SUPPORTED_POLICY_EXTENSIONS:
            logger.info(
                "Skipping unsupported policy file '%s' (extension=%s)",
                entry.name,
                extension,
            )
            continue
        documents.append(load_policy_document(entry))

    logger.info("Loaded %d policy document(s) from '%s'", len(documents), directory)
    return documents
