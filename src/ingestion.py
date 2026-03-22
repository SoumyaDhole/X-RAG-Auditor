import os
import re
import pymupdf4llm
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _clean_text(text: str) -> str:
    """
    Clean raw PDF text:
    - Collapse runs of whitespace/newlines
    - Normalize dashes
    - Preserve table structures (|)
    """
    # Normalize unicode dashes / hyphens
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    
    # Collapse excessive blank lines (keep at most one)
    text = re.sub(r"\n{3,}", "\n\n", text)
    
    # Strip trailing spaces on each line
    text = "\n".join(line.rstrip() for line in text.splitlines())
    
    # Remove standalone page-number lines (e.g. "Page 3 of 18" or just "3")
    # This prevents page numbers from breaking tables mid-way
    text = re.sub(r"(?m)^(Page\s+\d+\s+of\s+\d+|\bpage\b\s*\d+|\d+\s*/\s*\d+)\s*$", "", text)
    
    return text.strip()


def _enrich_metadata(doc: Document, path: str, original_page_num: int) -> Document:
    """
    Attach extra metadata for accurate citations.
    """
    text = doc.page_content
    
    # Cheap heuristic: grab the first line as a section hint
    lines = [l for l in text.strip().splitlines() if l.strip()]
    first_line = lines[0] if lines else ""
    section_hint = first_line[:80] if (first_line.isupper() or first_line.istitle()) else ""

    doc.metadata.update(
        {
            "source_file": os.path.basename(path),
            "page": original_page_num,  # 1-indexed passed from process_pdf
            "char_count": len(text),
            "section_hint": section_hint,
        }
    )
    return doc


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def process_pdf(path: str) -> list[Document]:
    """
    Load a PDF via PyMuPDF4LLM to preserve tables as Markdown,
    then split into insurance-aware chunks.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"PDF not found: {path}")

    print(f"[ingestion] Converting '{os.path.basename(path)}' to Markdown...")

    # ── Step 1: Load as Markdown ─────────────────────────────────────────────
    # This is the "Magic" step. 'page_chunks=True' returns a list of dicts,
    # one per page, allowing us to keep track of page numbers.
    md_pages = pymupdf4llm.to_markdown(path, page_chunks=True)
    
    raw_pages: list[Document] = []
    for i, page_data in enumerate(md_pages):
        page_content = _clean_text(page_data["text"])
        # Use 1-indexing for metadata immediately
        raw_pages.append(Document(
            page_content=page_content,
            metadata={"page": i + 1} 
        ))

    print(f"[ingestion] Loaded {len(raw_pages)} pages.")

    # ── Step 2: Split ─────────────────────────────────────────────────────────
    # We use a slightly larger chunk size (1500) because Markdown tables 
    # take up more space, and we want to keep table rows together.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=300,
        separators=[
            "\n\n",
            "\nSECTION", "\nSection", "\nCLAUSE", "\nClause",
            "\nSCHEDULE", "\nSchedule",
            "\nARTICLE", "\nArticle",
            "\nPART ", "\nPart ",
            # Numbered items "1.", "1.1", "(a)"
            r"\n\d+\.",
            r"\n\d+\.\d+",
            r"\n\([a-z]\)",
            # Fallback
            "\n", ". ", " ", "",
        ],
        is_separator_regex=True,
    )

    # Note: split_documents preserves the metadata (page num) from raw_pages
    chunks: list[Document] = splitter.split_documents(raw_pages)
    print(f"[ingestion] Split into {len(chunks)} raw chunks")

    # ── Step 3: Final Enrichment & Filtering ──────────────────────────────────
    enriched: list[Document] = []
    for chunk in chunks:
        # Pass the page number already stored in the chunk's metadata
        page_num = chunk.metadata.get("page", 1)
        chunk = _enrich_metadata(chunk, path, page_num)
        
        # skip near-empty chunks or noise
        if len(chunk.page_content.strip()) >= 50:
            enriched.append(chunk)

    print(f"[ingestion] {len(enriched)} clean chunks ready for indexing")
    return enriched
