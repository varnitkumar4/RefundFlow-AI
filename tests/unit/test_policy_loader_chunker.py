from pathlib import Path

import pytest

from src.rag import (
    DEFAULT_POLICIES_DIR,
    PolicyDocument,
    chunk_policy_document,
    chunk_policy_documents,
    load_policy_document,
    load_policy_documents,
)


def test_load_all_four_sample_policy_documents():
    docs = load_policy_documents(DEFAULT_POLICIES_DIR)
    assert len(docs) == 4
    filenames = [d.source_filename for d in docs]
    assert filenames == [
        "damaged_defective_items_policy.md",
        "general_refund_policy.md",
        "refund_evidence_requirements.md",
        "return_and_refund_conditions.md",
    ]

    by_name = {d.source_filename: d for d in docs}
    assert by_name["general_refund_policy.md"].policy_id == "POL-GEN-001"
    assert by_name["return_and_refund_conditions.md"].policy_id == "POL-RET-002"
    assert by_name["damaged_defective_items_policy.md"].policy_id == "POL-DMG-003"
    assert by_name["refund_evidence_requirements.md"].policy_id == "POL-EVD-004"

    for doc in docs:
        assert doc.title is not None
        assert doc.version == "1.0"
        assert doc.effective_date == "2026-12-18"
        assert doc.file_extension == ".md"


def test_metadata_extraction_markdown_and_txt(tmp_path: Path):
    txt_file = tmp_path / "sample_policy.txt"
    txt_file.write_text(
        "# Sample Text Policy\n"
        "Policy ID: POL-TXT-999\n"
        "Version: 2.3\n"
        "Effective Date: 2026-01-15\n\n"
        "## Section One\n"
        "Customers may request review.\n",
        encoding="utf-8",
    )

    doc = load_policy_document(txt_file)
    assert doc.source_filename == "sample_policy.txt"
    assert doc.file_extension == ".txt"
    assert doc.title == "Sample Text Policy"
    assert doc.policy_id == "POL-TXT-999"
    assert doc.version == "2.3"
    assert doc.effective_date == "2026-01-15"
    assert doc.metadata["policy_id"] == "POL-TXT-999"


def test_empty_file_and_unreadable_file_rejected(tmp_path: Path):
    empty_md = tmp_path / "empty.md"
    empty_md.write_text("   \n\n  ", encoding="utf-8")

    with pytest.raises(ValueError, match="is empty"):
        load_policy_document(empty_md)

    with pytest.raises(ValueError, match="is empty"):
        load_policy_documents(tmp_path)

    bad_encoding = tmp_path / "broken.txt"
    bad_encoding.write_bytes(b"\xff\xfe\x00\x80")
    with pytest.raises(ValueError, match="Unable to read"):
        load_policy_document(bad_encoding)


def test_unsupported_extension_and_missing_directory(tmp_path: Path):
    pdf_file = tmp_path / "policy.pdf"
    pdf_file.write_text("fake pdf bytes", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported policy file extension"):
        load_policy_document(pdf_file)

    valid_md = tmp_path / "valid.md"
    valid_md.write_text("# Valid Policy\n\n## Rule\nValid content.\n", encoding="utf-8")

    loaded = load_policy_documents(tmp_path)
    assert [d.source_filename for d in loaded] == ["valid.md"]

    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_policy_documents(tmp_path / "nonexistent_dir")


def test_heading_aware_chunking_and_hierarchy_isolation(tmp_path: Path):
    md = tmp_path / "hierarchy.md"
    md.write_text(
        "# Master Policy\n\n"
        "- **Policy ID:** `POL-TEST-01`\n"
        "- **Version:** `1.1`\n"
        "- **Effective Date:** `2026-05-01`\n\n"
        "## Excluded Items\n\n"
        "Perishable goods are excluded.\n\n"
        "### Exceptions\n\n"
        "Seller responsibility overrides exclusions.\n\n"
        "## Shipping Charges\n\n"
        "Original shipping is refunded for defective items.\n",
        encoding="utf-8",
    )

    doc = load_policy_document(md)
    chunks = chunk_policy_document(doc, chunk_size=500, chunk_overlap=50)

    assert len(chunks) == 4
    assert chunks[0].heading_hierarchy == ["Master Policy"]
    assert chunks[1].heading_hierarchy == ["Master Policy", "Excluded Items"]
    assert chunks[2].heading_hierarchy == [
        "Master Policy",
        "Excluded Items",
        "Exceptions",
    ]
    assert chunks[3].heading_hierarchy == ["Master Policy", "Shipping Charges"]

    # Unrelated sections must not be mixed together.
    assert "Shipping Charges" not in chunks[1].content
    assert "Perishable goods" not in chunks[3].content


def test_long_section_splitting_chunk_size_and_overlap(tmp_path: Path):
    long_paragraphs = "\n\n".join(
        f"Paragraph {i}: This policy clause explains verification step number {i} in detail."
        for i in range(1, 12)
    )
    doc = PolicyDocument(
        source_filename="long_policy.md",
        source_path=str(tmp_path / "long_policy.md"),
        file_extension=".md",
        content=(
            "# Long Policy\n"
            "- **Policy ID:** `POL-LONG-1`\n"
            "- **Version:** `1.0`\n"
            "- **Effective Date:** `2026-12-18`\n\n"
            f"## Detailed Clauses\n\n{long_paragraphs}\n"
        ),
        title="Long Policy",
        policy_id="POL-LONG-1",
        version="1.0",
        effective_date="2026-12-18",
    )

    with pytest.raises(ValueError, match="chunk_size"):
        chunk_policy_document(doc, chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError, match="chunk_overlap"):
        chunk_policy_document(doc, chunk_size=100, chunk_overlap=100)

    chunks = chunk_policy_document(doc, chunk_size=220, chunk_overlap=45)
    assert len(chunks) >= 4
    assert all(0 < len(c.content) <= 220 for c in chunks)

    detailed_chunks = [c for c in chunks if c.section_title == "Detailed Clauses"]
    assert len(detailed_chunks) >= 3
    assert [c.section_chunk_index for c in detailed_chunks] == list(
        range(len(detailed_chunks))
    )
    assert all(c.policy_id == "POL-LONG-1" for c in detailed_chunks)
    assert all(
        c.heading_hierarchy == ["Long Policy", "Detailed Clauses"]
        for c in detailed_chunks
    )

    # Verify adjacent chunks in the split section share overlap text.
    overlap_found = False
    for prev, nxt in zip(detailed_chunks, detailed_chunks[1:]):
        tail_words = prev.content.split()[-3:]
        if any(word in nxt.content for word in tail_words):
            overlap_found = True
            break
    assert overlap_found is True

    # Verify no content loss: every paragraph must appear in at least one chunk.
    combined = "\n".join(c.content for c in detailed_chunks)
    for i in range(1, 12):
        assert f"Paragraph {i}: This policy clause explains verification step number {i} in detail." in combined


def test_deterministic_chunk_ids_metadata_and_no_content_loss_across_all_policies():
    docs = load_policy_documents(DEFAULT_POLICIES_DIR)
    chunks_run_1 = chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100)
    chunks_run_2 = chunk_policy_documents(docs, chunk_size=700, chunk_overlap=100)

    assert len(chunks_run_1) > 15
    assert [c.chunk_id for c in chunks_run_1] == [c.chunk_id for c in chunks_run_2]
    assert len({c.chunk_id for c in chunks_run_1}) == len(chunks_run_1)

    for chunk in chunks_run_1:
        assert chunk.content.strip() != ""
        assert chunk.char_count == len(chunk.content)
        assert chunk.policy_id is not None
        assert chunk.version == "1.0"
        assert chunk.effective_date == "2026-12-18"
        assert chunk.metadata["source_filename"] == chunk.source_filename
        assert chunk.metadata["section_title"] == chunk.section_title
        assert chunk.metadata["chunk_index"] == chunk.chunk_index

    # Verify no meaningful line from any source policy document was lost during chunking.
    for doc in docs:
        doc_chunks = [c for c in chunks_run_1 if c.source_filename == doc.source_filename]
        combined_doc_text = "\n".join(c.content for c in doc_chunks)
        for line in doc.content.split("\n"):
            stripped = line.strip()
            if not stripped or stripped == "---":
                continue
            assert stripped in combined_doc_text
