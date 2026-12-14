"""
pdf_processor.py
Validates a PDF, extracts its text page by page, and cleans the text.
"""

import hashlib
import re
import sys
from pathlib import Path

import pymupdf

import config


class PDFProcessingError(Exception):
    """Raised when a PDF cannot be used. The message is safe to show to the user."""


def validate_pdf_file(file_path):
    """Check that the file exists, is a real PDF, and is not empty or too large."""
    path = Path(file_path)

    if not path.exists():
        raise PDFProcessingError(f"File not found: {path.name}")

    if path.suffix.lower() != ".pdf":
        raise PDFProcessingError(f"'{path.name}' is not a PDF file.")

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise PDFProcessingError(f"'{path.name}' is an empty file.")

    if size_bytes > config.MAX_PDF_SIZE_MB * 1024 * 1024:
        raise PDFProcessingError(
            f"'{path.name}' is larger than {config.MAX_PDF_SIZE_MB} MB."
        )

    # Every real PDF starts with these 5 bytes
    with open(path, "rb") as file:
        if file.read(5) != b"%PDF-":
            raise PDFProcessingError(
                f"'{path.name}' is not a valid PDF (wrong file signature)."
            )


def compute_file_hash(file_path):
    """Return a SHA-256 fingerprint of the file's content (used to detect duplicates)."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(8192), b""):
            sha256.update(block)
    return sha256.hexdigest()


def clean_text(text):
    """Remove junk characters and extra whitespace from extracted text."""
    text = text.replace("\x00", "")                       # null characters
    text = text.replace("\r\n", "\n").replace("\r", "\n")  # unify line endings
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)           # join words split by a hyphen at line end
    text = re.sub(r"[ \t]+", " ", text)                    # many spaces/tabs -> one space
    text = re.sub(r" ?\n ?", "\n", text)                   # remove spaces around line breaks
    text = re.sub(r"\n{3,}", "\n\n", text)                 # max one blank line in a row
    return text.strip()


def extract_pages(file_path):
    """Read the PDF and return (total_pages, list of {page_number, text})."""
    path = Path(file_path)
    pages = []

    try:
        with pymupdf.open(path) as doc:
            if doc.needs_pass:
                raise PDFProcessingError(f"'{path.name}' is password-protected.")

            total_pages = doc.page_count
            for index in range(total_pages):
                raw_text = doc.load_page(index).get_text("text")
                cleaned = clean_text(raw_text)
                if cleaned:                                # skip pages with no text
                    pages.append({"page_number": index + 1, "text": cleaned})

    except PDFProcessingError:
        raise
    except Exception as error:
        raise PDFProcessingError(
            f"'{path.name}' could not be read. It may be corrupted."
        ) from error

    return total_pages, pages


def process_pdf(file_path):
    """Full pipeline for one PDF: validate -> extract -> clean. Returns a dictionary."""
    validate_pdf_file(file_path)
    path = Path(file_path)

    total_pages, pages = extract_pages(path)

    if not pages:
        raise PDFProcessingError(
            f"'{path.name}' has no readable text. It may be a scanned PDF "
            "(images only), which this app cannot read."
        )

    return {
        "file_name": path.name,
        "file_hash": compute_file_hash(path),
        "total_pages": total_pages,
        "pages": pages,
    }


# ---------- Manual test: python pdf_processor.py "path\to\file.pdf" ----------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python pdf_processor.py "path\\to\\file.pdf"')
        sys.exit(1)

    try:
        result = process_pdf(sys.argv[1])
    except PDFProcessingError as error:
        print("ERROR:", error)
        sys.exit(1)

    print("File name      :", result["file_name"])
    print("File hash      :", result["file_hash"][:12], "...")
    print("Total pages    :", result["total_pages"])
    print("Pages with text:", len(result["pages"]))

    first = result["pages"][0]
    print(f"\n--- Page {first['page_number']} (first 500 characters) ---")
    print(first["text"][:500])