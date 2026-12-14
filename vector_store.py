"""
vector_store.py
The only file that talks to ChromaDB: add, search, list and delete chunks.
"""

import chromadb
from chromadb.config import Settings

import config

COLLECTION_NAME = "documents"


class VectorStoreError(Exception):
    """Raised when the vector database fails. The message is safe to show to the user."""


_client = None
_collection = None


def get_collection():
    """Open (or create) the ChromaDB collection. The result is reused after the first call."""
    global _client, _collection
    if _collection is not None:
        return _collection

    try:
        config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(
            path=str(config.CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
        try:
            # Newer ChromaDB versions
            _collection = _client.get_or_create_collection(
                name=COLLECTION_NAME,
                configuration={"hnsw": {"space": "cosine"}},
            )
        except TypeError:
            # Older ChromaDB versions
            _collection = _client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
    except Exception as error:
        raise VectorStoreError("Could not open the vector database.") from error

    return _collection


def add_chunks(chunks, vectors):
    """Save chunks together with their embedding vectors."""
    if not chunks:
        raise VectorStoreError("There are no chunks to save.")
    if len(chunks) != len(vectors):
        raise VectorStoreError("The number of chunks and embeddings does not match.")

    try:
        collection = get_collection()
        collection.upsert(
            ids=[chunk["chunk_id"] for chunk in chunks],
            embeddings=vectors,
            documents=[chunk["text"] for chunk in chunks],
            metadatas=[chunk["metadata"] for chunk in chunks],
        )
    except VectorStoreError:
        raise
    except Exception as error:
        raise VectorStoreError("Could not save the chunks to the vector database.") from error


def document_exists(file_hash):
    """True if a document with this content fingerprint is already indexed."""
    try:
        found = get_collection().get(where={"file_hash": file_hash}, limit=1)
        return len(found["ids"]) > 0
    except VectorStoreError:
        raise
    except Exception as error:
        raise VectorStoreError("Could not check the vector database.") from error


def search(query_vector, top_k=4, file_hash=None):
    """
    Find the chunks closest in meaning to the question vector.
    Returns a list of {"chunk_id", "text", "metadata", "score"}, best first.
    score = cosine similarity (higher = more similar).
    """
    try:
        collection = get_collection()
        total = collection.count()
        if total == 0:
            return []

        query_args = {
            "query_embeddings": [query_vector],
            "n_results": min(top_k, total),
            "include": ["documents", "metadatas", "distances"],
        }
        if file_hash:
            query_args["where"] = {"file_hash": file_hash}

        raw = collection.query(**query_args)

        results = []
        for chunk_id, text, metadata, distance in zip(
            raw["ids"][0], raw["documents"][0], raw["metadatas"][0], raw["distances"][0]
        ):
            results.append(
                {
                    "chunk_id": chunk_id,
                    "text": text,
                    "metadata": metadata,
                    "score": 1 - distance,   # cosine distance -> similarity
                }
            )
        return results

    except VectorStoreError:
        raise
    except Exception as error:
        raise VectorStoreError("The search in the vector database failed.") from error


def list_documents():
    """Return one summary per indexed document."""
    try:
        data = get_collection().get(include=["metadatas"])
    except VectorStoreError:
        raise
    except Exception as error:
        raise VectorStoreError("Could not read the document list.") from error

    documents = {}
    for metadata in data["metadatas"]:
        entry = documents.setdefault(
            metadata["file_hash"],
            {
                "file_name": metadata["file_name"],
                "file_hash": metadata["file_hash"],
                "chunk_count": 0,
                "pages": set(),
            },
        )
        entry["chunk_count"] += 1
        entry["pages"].add(metadata["page_number"])

    summary = []
    for entry in documents.values():
        entry["page_count"] = len(entry.pop("pages"))
        summary.append(entry)
    return sorted(summary, key=lambda item: item["file_name"].lower())


def delete_document(file_hash):
    """Remove every chunk of one document. Returns how many chunks were removed."""
    try:
        collection = get_collection()
        found = collection.get(where={"file_hash": file_hash})
        count = len(found["ids"])
        if count:
            collection.delete(where={"file_hash": file_hash})
        return count
    except VectorStoreError:
        raise
    except Exception as error:
        raise VectorStoreError("Could not delete the document.") from error


def clear_all():
    """Delete everything and start with an empty collection."""
    global _collection
    try:
        get_collection()                        # makes sure the client exists
        _client.delete_collection(COLLECTION_NAME)
        _collection = None
        get_collection()                        # create a fresh empty one
    except VectorStoreError:
        raise
    except Exception as error:
        raise VectorStoreError("Could not clear the vector database.") from error


def get_status():
    """Small summary for the dashboard."""
    try:
        collection = get_collection()
        return {
            "ok": True,
            "total_chunks": collection.count(),
            "total_documents": len(list_documents()),
            "location": str(config.CHROMA_DIR),
        }
    except VectorStoreError as error:
        return {"ok": False, "error": str(error)}


# ---------- Manual test tool ----------
# python vector_store.py status
# python vector_store.py ingest "data\file.pdf"
# python vector_store.py list
# python vector_store.py search "your question"
# python vector_store.py delete <first characters of the file hash>
# python vector_store.py clear
if __name__ == "__main__":
    import sys

    from embedding_manager import EmbeddingError, embed_documents, embed_query
    from pdf_processor import PDFProcessingError, process_pdf
    from text_splitter import split_document

    arguments = sys.argv[1:]
    command = arguments[0] if arguments else ""

    try:
        if command == "status":
            print(get_status())

        elif command == "ingest" and len(arguments) >= 2:
            document = process_pdf(arguments[1])
            if document_exists(document["file_hash"]):
                print(f"Duplicate - already indexed, skipped: {document['file_name']}")
            else:
                chunks = split_document(document)
                vectors = embed_documents([chunk["text"] for chunk in chunks])
                add_chunks(chunks, vectors)
                print(f"Indexed {len(chunks)} chunks from {document['file_name']}")

        elif command == "list":
            documents = list_documents()
            if not documents:
                print("No documents indexed yet.")
            for item in documents:
                print(f"{item['file_name']} | hash {item['file_hash'][:12]} | "
                      f"{item['chunk_count']} chunks | {item['page_count']} pages")

        elif command == "search" and len(arguments) >= 2:
            question = " ".join(arguments[1:])
            results = search(embed_query(question), top_k=4)
            print(f"Question: {question}\n")
            if not results:
                print("The database is empty.")
            for rank, item in enumerate(results, start=1):
                meta = item["metadata"]
                print(f"#{rank}  score {item['score']:.3f}  |  "
                      f"{meta['file_name']}, page {meta['page_number']}")
                print("    " + item["text"][:150].replace("\n", " ") + "...\n")

        elif command == "delete" and len(arguments) >= 2:
            matches = [d for d in list_documents()
                       if d["file_hash"].startswith(arguments[1])]
            if not matches:
                print("No document found with that hash.")
            else:
                removed = delete_document(matches[0]["file_hash"])
                print(f"Deleted {matches[0]['file_name']} ({removed} chunks removed)")

        elif command == "clear":
            clear_all()
            print("Vector database cleared.")

        else:
            print("Commands: status | ingest <pdf> | list | search <question> | "
                  "delete <hash> | clear")

    except (PDFProcessingError, EmbeddingError, VectorStoreError) as error:
        print("ERROR:", error)
