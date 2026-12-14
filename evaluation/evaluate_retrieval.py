"""
evaluate_retrieval.py
Measures retrieval quality on its own, without the language model.
Run from the project folder:  python evaluation/evaluate_retrieval.py
"""

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
import vector_store
from embedding_manager import embed_documents, embed_query
from pdf_processor import process_pdf
from text_splitter import split_document

PDF_PATH = ROOT / "data" / "northwind_handbook.pdf"
QUESTIONS_PATH = ROOT / "evaluation" / "questions.json"
RESULTS_PATH = ROOT / "evaluation" / "retrieval_results.md"
TEMP_ROOT = ROOT / "data" / "eval_tmp"            # throw-away test databases (ignored by Git)
CONFIGS = [(1000, 200), (500, 100), (300, 60)]    # (chunk size, overlap); the first is our current setting
K_VALUES = (1, 3, 4, 5)
MAX_K = max(K_VALUES)
THRESHOLDS = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75)

LOG = []


def emit(text=""):
    """Print a line and also remember it for the saved report."""
    print(text)
    LOG.append(text)


def load_questions():
    return json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))


def embed_all(questions):
    """Embed every question once; all test configurations reuse these vectors."""
    vectors = {}
    for number, question in enumerate(questions, start=1):
        vectors[question["id"]] = embed_query(question["question"])
        if number % 25 == 0:
            print(f"  embedded {number}/{len(questions)} questions")
        time.sleep(0.2)
    return vectors


def build_index(chunk_size, overlap):
    """Index the handbook in a fresh throw-away database. Your real database is not touched."""
    config.CHROMA_DIR = TEMP_ROOT / f"cs{chunk_size}_{int(time.time())}"
    config.CHUNK_SIZE = chunk_size
    config.CHUNK_OVERLAP = overlap
    vector_store._collection = None          # makes vector_store open the new database
    chunks = split_document(process_pdf(PDF_PATH))
    vector_store.add_chunks(chunks, embed_documents([c["text"] for c in chunks]))
    return len(chunks)


def contains_any(text, alternatives):
    text = text.lower()
    return any(alt.lower() in text for alt in alternatives)


def is_relevant(chunk, question):
    """Relevant = on a gold page AND contains one of the expected answer strings."""
    if chunk["metadata"]["page_number"] not in question["gold_pages"]:
        return False
    return any(contains_any(chunk["text"], group) for group in question["expected"])


def score_question(question, results, k):
    """Returns (hit, precision, recall, reciprocal rank) for the top-k chunks."""
    top = results[:k]
    flags = [is_relevant(chunk, question) for chunk in top]

    covered = 0
    for group in question["expected"]:
        if any(chunk["metadata"]["page_number"] in question["gold_pages"]
               and contains_any(chunk["text"], group) for chunk in top):
            covered += 1

    reciprocal = 0.0
    for rank, flag in enumerate(flags, start=1):
        if flag:
            reciprocal = 1.0 / rank
            break

    hit = 1.0 if any(flags) else 0.0
    return hit, sum(flags) / k, covered / len(question["expected"]), reciprocal


def evaluate_config(answerable, query_vectors):
    """Retrieve the top chunks for every answerable question and score them."""
    retrieved = {q["id"]: vector_store.search(query_vectors[q["id"]], top_k=MAX_K)
                 for q in answerable}
    table = {}
    for k in K_VALUES:
        rows = [score_question(q, retrieved[q["id"]], k) for q in answerable]
        table[k] = [sum(row[i] for row in rows) / len(rows) for i in range(4)]
    return table, retrieved


def print_table(title, chunk_count, table):
    emit(f"\n{title}  ({chunk_count} chunks)")
    emit("   K   Hit@K   Precision@K   Recall@K   MRR@K")
    for k in K_VALUES:
        hit, precision, recall, mrr = table[k]
        emit(f"  {k:>2}   {hit:.3f}   {precision:>9.3f}   {recall:>8.3f}   {mrr:.3f}")


def print_misses(answerable, retrieved, limit=12):
    """List the questions where no relevant chunk reached the top 4."""
    misses = [q for q in answerable if score_question(q, retrieved[q["id"]], 4)[0] == 0.0]
    emit(f"\nQuestions with no relevant chunk in the top 4: {len(misses)} of {len(answerable)}")
    for q in misses[:limit]:
        pages = [c["metadata"]["page_number"] for c in retrieved[q["id"]][:4]]
        emit(f"  {q['id']}  gold page {q['gold_pages']}  retrieved pages {pages}  |  {q['question']}")


def threshold_sweep(questions, answerable, query_vectors, retrieved):
    """For each cut-off: how many good questions survive, how many bad ones are stopped."""
    best_relevant = []
    for q in answerable:
        scores = [c["score"] for c in retrieved[q["id"]][:4] if is_relevant(c, q)]
        best_relevant.append(max(scores) if scores else 0.0)

    off_topic = {}
    for kind in ("unanswerable", "irrelevant"):
        off_topic[kind] = [vector_store.search(query_vectors[q["id"]], top_k=1)[0]["score"]
                           for q in questions if q["type"] == kind]

    emit("\nScore ranges (cosine similarity)")
    emit(f"  best relevant chunk, answerable questions : median {statistics.median(best_relevant):.3f}, lowest {min(best_relevant):.3f}")
    for kind, scores in off_topic.items():
        emit(f"  top chunk, {kind:<12} questions     : median {statistics.median(scores):.3f}, highest {max(scores):.3f}")

    emit("\nThreshold sweep")
    emit("  threshold   answerable kept   unanswerable rejected   irrelevant rejected")
    for t in THRESHOLDS:
        kept = sum(score >= t for score in best_relevant) / len(best_relevant)
        rejected_u = sum(s < t for s in off_topic["unanswerable"]) / len(off_topic["unanswerable"])
        rejected_i = sum(s < t for s in off_topic["irrelevant"]) / len(off_topic["irrelevant"])
        emit(f"     {t:.2f}         {kept:>6.1%}             {rejected_u:>6.1%}                 {rejected_i:>6.1%}")


def main():
    questions = load_questions()
    answerable = [q for q in questions if q["type"] in ("answerable", "multi_page")]
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"Loaded {len(questions)} questions ({len(answerable)} answerable). Embedding them once...")
    query_vectors = embed_all(questions)

    for index, (size, overlap) in enumerate(CONFIGS):
        print(f"\nBuilding the index with chunk size {size}, overlap {overlap} ...")
        chunk_count = build_index(size, overlap)
        table, retrieved = evaluate_config(answerable, query_vectors)
        label = f"Chunk size {size} / overlap {overlap}" + ("  [current setting]" if index == 0 else "")
        print_table(label, chunk_count, table)
        if index == 0:
            threshold_sweep(questions, answerable, query_vectors, retrieved)
            print_misses(answerable, retrieved)

    RESULTS_PATH.write_text("\n".join(LOG), encoding="utf-8")
    print(f"\nA copy of this report was saved to {RESULTS_PATH}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("EVALUATION STOPPED:", type(error).__name__, error)
        sys.exit(1)
