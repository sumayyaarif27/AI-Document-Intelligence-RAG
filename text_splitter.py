"""
text_splitter.py
Splits each page of a processed PDF into smaller chunks and attaches metadata
(file name, page number, ...) to every chunk.
"""

from recursive_splitter import RecursiveCharacterTextSplitter

import config


def create_splitter(chunk_size=None, chunk_overlap=None):
    """Build the splitter. Settings come from config.py unless overridden."""
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or config.CHUNK_SIZE,
        chunk_overlap=chunk_overlap or config.CHUNK_OVERLAP,
        # Try to split at these places, in this order:
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def split_document(processed_doc):
    """
    Take the dictionary returned by pdf_processor.process_pdf() and
    return a list of chunks. Each chunk looks like:
        {"chunk_id": "...", "text": "...", "metadata": {...}}
    """
    splitter = create_splitter()
    file_hash = processed_doc["file_hash"]
    chunks = []
    chunk_index = 0   # counts chunks across the whole document

    for page in processed_doc["pages"]:
        # Split one page at a time so the page number stays accurate
        for piece in splitter.split_text(page["text"]):
            piece = piece.strip()
            if not piece:
                continue

            chunks.append(
                {
                    "chunk_id": f"{file_hash[:16]}_{chunk_index}",
                    "text": piece,
                    "metadata": {
                        "file_name": processed_doc["file_name"],
                        "file_hash": file_hash,
                        "page_number": page["page_number"],
                        "chunk_index": chunk_index,
                    },
                }
            )
            chunk_index += 1

    return chunks


# ---------- Manual test: python text_splitter.py "path\to\file.pdf" ----------
if __name__ == "__main__":
    import sys

    from pdf_processor import PDFProcessingError, process_pdf

    if len(sys.argv) < 2:
        print('Usage: python text_splitter.py "path\\to\\file.pdf"')
        sys.exit(1)

    try:
        document = process_pdf(sys.argv[1])
    except PDFProcessingError as error:
        print("ERROR:", error)
        sys.exit(1)

    all_chunks = split_document(document)
    lengths = [len(chunk["text"]) for chunk in all_chunks]

    print(f"File            : {document['file_name']}")
    print(f"Pages with text : {len(document['pages'])}")
    print(f"Total chunks    : {len(all_chunks)}")
    print(f"Chunk length    : min {min(lengths)}, max {max(lengths)}, "
          f"average {sum(lengths) // len(lengths)} characters")

    print("\nChunks per page:")
    for page in document["pages"]:
        number = page["page_number"]
        count = sum(1 for c in all_chunks if c["metadata"]["page_number"] == number)
        print(f"  Page {number}: {count} chunk(s)")

    print("\n--- First 3 chunks ---")
    for chunk in all_chunks[:3]:
        print(f"\n[{chunk['chunk_id']}] page {chunk['metadata']['page_number']}, "
              f"{len(chunk['text'])} characters")
        print(chunk["text"])
