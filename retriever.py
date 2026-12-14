"""
retriever.py
Turns a question into the most relevant document chunks and decides
whether those chunks are good enough to answer from.
"""

import config
from embedding_manager import embed_query
from vector_store import search


def retrieve(question, top_k=None, min_score=None, file_hash=None):
    """
    Find the chunks that best match the question.

    Returns a dictionary:
        results           - all chunks found (best first), each with "is_relevant"
        relevant_results  - only the chunks whose score reaches min_score
        has_relevant      - True if at least one chunk is good enough
        top_score         - the best score (None if the database is empty)

    Raises EmbeddingError or VectorStoreError if something fails.
    """
    top_k = top_k or config.TOP_K
    min_score = config.MIN_SIMILARITY if min_score is None else min_score

    query_vector = embed_query(question)
    results = search(query_vector, top_k=top_k, file_hash=file_hash)

    for item in results:
        item["is_relevant"] = item["score"] >= min_score

    relevant = [item for item in results if item["is_relevant"]]

    return {
        "question": question,
        "results": results,
        "relevant_results": relevant,
        "has_relevant": len(relevant) > 0,
        "top_score": results[0]["score"] if results else None,
        "min_score": min_score,
        "top_k": top_k,
    }


# ---------- Manual test ----------
# python retriever.py "your question"
# python retriever.py "your question" 6        (6 chunks instead of the default)
# python retriever.py "your question" 6 0.55   (6 chunks, threshold 0.55)
if __name__ == "__main__":
    import sys

    from embedding_manager import EmbeddingError
    from vector_store import VectorStoreError

    args = sys.argv[1:]
    if not args:
        print('Usage: python retriever.py "question" [top_k] [min_score]')
        sys.exit(1)

    question = args[0]
    top_k = int(args[1]) if len(args) > 1 else None
    min_score = float(args[2]) if len(args) > 2 else None

    try:
        outcome = retrieve(question, top_k=top_k, min_score=min_score)
    except (EmbeddingError, VectorStoreError) as error:
        print("ERROR:", error)
        sys.exit(1)

    print(f"Question  : {outcome['question']}")
    print(f"Settings  : top_k = {outcome['top_k']}, threshold = {outcome['min_score']}")

    if not outcome["results"]:
        print("Verdict   : the database is empty - upload a document first.")
    elif outcome["has_relevant"]:
        print(f"Verdict   : FOUND - {len(outcome['relevant_results'])} of "
              f"{len(outcome['results'])} chunks pass the threshold")
    else:
        print(f"Verdict   : NOT FOUND - best score {outcome['top_score']:.3f} "
              f"is below the threshold")

    print()
    for rank, item in enumerate(outcome["results"], start=1):
        meta = item["metadata"]
        tag = "KEEP" if item["is_relevant"] else "DROP"
        print(f"#{rank} [{tag}] score {item['score']:.3f} | "
              f"{meta['file_name']}, page {meta['page_number']}")
        print("     " + item["text"][:110].replace("\n", " ") + "...")
