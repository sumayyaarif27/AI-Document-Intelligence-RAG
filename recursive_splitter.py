"""
recursive_splitter.py
A small text splitter that works like LangChain's RecursiveCharacterTextSplitter:
it tries to split at paragraphs first, then lines, then sentences, then words,
and only cuts inside a word as the very last choice. Neighbouring chunks share
a little text (the overlap) so that nothing important is lost at the edges.
"""

import re


def _split_keeping_separator(text, separator):
    """Split at the separator, keeping it at the start of each following piece."""
    if not separator:
        return list(text)
    parts = re.split("(" + re.escape(separator) + ")", text)
    pieces = [parts[0]]
    for index in range(1, len(parts) - 1, 2):
        pieces.append(parts[index] + parts[index + 1])
    return [piece for piece in pieces if piece != ""]


def _merge_pieces(pieces, chunk_size, chunk_overlap):
    """Join small pieces into chunks of at most chunk_size characters, with overlap."""
    chunks = []
    current = []     # pieces of the chunk being built
    total = 0        # their combined length

    for piece in pieces:
        if current and total + len(piece) > chunk_size:
            chunk = "".join(current).strip()
            if chunk:
                chunks.append(chunk)
            # keep only the tail of the finished chunk as overlap
            while current and (total > chunk_overlap or total + len(piece) > chunk_size):
                total -= len(current[0])
                current.pop(0)
        current.append(piece)
        total += len(piece)

    last = "".join(current).strip()
    if last:
        chunks.append(last)
    return chunks


class RecursiveCharacterTextSplitter:
    """Same name and settings as LangChain's splitter, so other files need no changes."""

    def __init__(self, chunk_size=1000, chunk_overlap=200, separators=None):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", " ", ""]

    def split_text(self, text):
        return self._split(text, self.separators)

    def _split(self, text, separators):
        # Use the first separator that really occurs in the text
        separator = separators[-1]
        remaining = []
        for index, candidate in enumerate(separators):
            if candidate == "":
                separator = candidate
                break
            if candidate in text:
                separator = candidate
                remaining = separators[index + 1:]
                break

        chunks = []
        small = []      # neighbouring pieces that already fit
        for piece in _split_keeping_separator(text, separator):
            if len(piece) < self.chunk_size:
                small.append(piece)
                continue
            if small:
                chunks.extend(_merge_pieces(small, self.chunk_size, self.chunk_overlap))
                small = []
            if remaining:
                chunks.extend(self._split(piece, remaining))   # too big: split it finer
            else:
                chunks.append(piece)
        if small:
            chunks.extend(_merge_pieces(small, self.chunk_size, self.chunk_overlap))
        return chunks
