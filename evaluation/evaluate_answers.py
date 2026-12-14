"""
evaluate_answers.py
Measures answer quality: correctness, citations, refusals and numeric grounding.
Uses the real pipeline (retrieval + Gemini) on the handbook indexed in the app's database.
Run from the project folder:  python evaluation/evaluate_answers.py
"""

import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from embedding_manager import EmbeddingError
from rag_chain import RAGError, answer_question
from vector_store import VectorStoreError, get_status

QUESTIONS_PATH = ROOT / "evaluation" / "questions.json"
RESULTS_PATH = ROOT / "evaluation" / "answer_results.md"
PAUSE_SECONDS = 3          # pause between questions, to be gentle with the API limits
NUMBER_PATTERN = re.compile(r"\d[\d,.:]*\d|\d")

LOG = []


def emit(text=""):
    """Print a line and also remember it for the saved report."""
    print(text)
    LOG.append(text)


def select_questions(questions):
    """Every 4th single-fact question plus ALL multi-page, unanswerable and irrelevant ones."""
    single = [q for q in questions if q["type"] == "answerable"]
    others = [q for q in questions if q["type"] != "answerable"]
    return single[::4] + others


def ask(question_text):
    """Returns (result, seconds, error). Tries twice because the API can be busy."""
    error = None
    for _ in range(2):
        start = time.time()
        try:
            result = answer_question(question_text)
            return result, time.time() - start, None
        except (RAGError, EmbeddingError, VectorStoreError) as problem:
            error = str(problem)
            time.sleep(5)
    return None, 0.0, error


def contains_any(text, alternatives):
    text = text.lower()
    return any(alt.lower() in text for alt in alternatives)


def numbers_in(text):
    """Numbers in a text, ignoring citation markers such as [1] or [1, 2]."""
    text = re.sub(r"\[\d+(?:,\s*\d+)*\]", " ", text)
    return {number.strip(",.:") for number in NUMBER_PATTERN.findall(text)}


def judge(question, result):
    """Turns one pipeline result into a dictionary of pass/fail facts."""
    answered = result["status"] in ("answered", "partially_answered")
    cited_pages = sorted({c["page_number"] for c in result["citations"]})
    gold = set(question["gold_pages"])
    context = " ".join(c["text"] for c in result["retrieval"]["relevant_results"])
    return {
        "id": question["id"],
        "type": question["type"],
        "question": question["question"],
        "status": result["status"],
        "answered": answered,
        "correct": answered and all(contains_any(result["answer"], g) for g in question["expected"]),
        "cited_gold_page": bool(cited_pages) and bool(gold & set(cited_pages)),
        "citations_all_on_gold": bool(cited_pages) and set(cited_pages) <= gold,
        "cited_all_gold": bool(gold) and gold <= set(cited_pages),
        "grounded": numbers_in(result["answer"]) <= numbers_in(context),
        "cited_pages": cited_pages,
        "answer": result["answer"],
        "source": " | ".join(c["text"][:200] for c in result["citations"]),
    }


def percent(count, total):
    return f"{count}/{total} ({count / total:.1%})" if total else "n/a"


def report(records, errors, latencies):
    single = [r for r in records if r["type"] == "answerable"]
    multi = [r for r in records if r["type"] == "multi_page"]
    unanswerable = [r for r in records if r["type"] == "unanswerable"]
    irrelevant = [r for r in records if r["type"] == "irrelevant"]
    answered = [r for r in single if r["answered"]]

    emit("\nANSWER QUALITY (single-fact questions)")
    emit(f"  Questions asked                       : {len(single)}")
    emit(f"  Answered (not refused)                : {percent(len(answered), len(single))}")
    emit(f"  Correct answer (expected facts found) : {percent(sum(r['correct'] for r in single), len(single))}")
    emit(f"  Cited a correct page                  : {percent(sum(r['cited_gold_page'] for r in answered), len(answered))}")
    emit(f"  All citations on correct pages        : {percent(sum(r['citations_all_on_gold'] for r in answered), len(answered))}")
    emit(f"  Numbers grounded in the sources       : {percent(sum(r['grounded'] for r in answered), len(answered))}")

    emit("\nQUESTIONS SPREAD OVER TWO PAGES")
    emit(f"  Correct (both facts in the answer)    : {percent(sum(r['correct'] for r in multi), len(multi))}")
    emit(f"  Both pages cited                      : {percent(sum(r['cited_all_gold'] for r in multi), len(multi))}")

    emit("\nREFUSALS (the answer is not in the document)")
    emit(f"  Unanswerable, correctly 'not found'   : {percent(sum(r['status'] == 'not_found' for r in unanswerable), len(unanswerable))}")
    emit(f"  Irrelevant, correctly 'not found'     : {percent(sum(r['status'] == 'not_found' for r in irrelevant), len(irrelevant))}")

    emit("\nSYSTEM")
    emit(f"  Questions that failed with an API error: {len(errors)}")
    if latencies:
        emit(f"  Seconds per question: median {statistics.median(latencies):.1f}, slowest {max(latencies):.1f}")


def show_failures(records):
    emit("\nQUESTIONS TO READ BY HAND")
    shown = 0
    for r in records:
        bad_answer = r["type"] in ("answerable", "multi_page") and not r["correct"]
        bad_refusal = r["type"] in ("unanswerable", "irrelevant") and r["status"] != "not_found"
        ungrounded = r["answered"] and not r["grounded"]
        if bad_answer or bad_refusal or ungrounded:
            shown += 1
            emit(f"\n  {r['id']} [{r['type']}] {r['question']}")
            emit(f"     status {r['status']}, cited pages {r['cited_pages']}")
            emit(f"     answer: {r['answer'][:300]}")
    if shown == 0:
        emit("  none, every check passed")


def show_samples(records, count=6):
    chosen = [r for r in records if r["answered"] and r["type"] == "answerable"][::5][:count]
    emit("\nSAMPLE FOR A MANUAL FAITHFULNESS CHECK (read each answer next to its source)")
    for r in chosen:
        emit(f"\n  {r['id']}: {r['question']}")
        emit(f"     answer: {r['answer'][:250]}")
        emit(f"     source: {r['source'][:350]}")


def main():
    status = get_status()
    if not status["ok"] or status["total_documents"] != 1 or status["total_chunks"] != 20:
        print("Warning: the database should contain ONLY northwind_handbook.pdf (20 chunks). "
              f"It has {status.get('total_documents')} document(s) and {status.get('total_chunks')} chunks, "
              "so the results may be unreliable.")

    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    chosen = select_questions(questions)
    print(f"Testing {len(chosen)} questions with the real pipeline. This takes a few minutes...")

    records, errors, latencies = [], [], []
    for number, question in enumerate(chosen, start=1):
        result, seconds, error = ask(question["question"])
        if result is None:
            errors.append((question["id"], error))
        else:
            records.append(judge(question, result))
            latencies.append(seconds)
        if number % 10 == 0:
            print(f"  done {number}/{len(chosen)}")
        time.sleep(PAUSE_SECONDS)

    report(records, errors, latencies)
    show_failures(records)
    show_samples(records)
    for question_id, error in errors:
        emit(f"\n  API error on {question_id}: {error}")

    RESULTS_PATH.write_text("\n".join(LOG), encoding="utf-8")
    print(f"\nA copy of this report was saved to {RESULTS_PATH}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("EVALUATION STOPPED:", type(error).__name__, error)
        sys.exit(1)
