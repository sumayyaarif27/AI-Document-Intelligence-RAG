"""
rag_chain.py
The full question-answering flow:
retrieve -> build prompt -> ask Gemini -> validate the answer -> attach citations.
"""

import json
import re
import time

from google.genai import types
from pydantic import BaseModel, Field

import config
import prompt_templates
from embedding_manager import _is_retryable, get_client
from retriever import retrieve


class RAGError(Exception):
    """Raised when an answer cannot be produced. The message is safe to show to the user."""


class ModelAnswer(BaseModel):
    """The JSON structure we ask Gemini to return."""

    status: str = Field(description='One of: "answered", "partially_answered", "not_found".')
    answer: str = Field(description="The answer text, with chunk markers like [1].")
    sources_used: list[int] = Field(description="Numbers of the chunks the answer is based on.")


VALID_STATUSES = {"answered", "partially_answered", "not_found"}


def _llm_error_message(error):
    """Turn a raw API error into a short message for the user."""
    code = getattr(error, "code", None)
    if code == 429:
        return "Gemini rate limit reached. Please wait a minute and try again."
    if code in (401, 403):
        return "Gemini rejected the API key. Check GEMINI_API_KEY in your .env file."
    if code == 404:
        return "The language model was not found. Check LLM_MODEL in config.py."
    if code == 400:
        return "Gemini could not process this request."
    if isinstance(code, int) and code >= 500:
        return "Gemini is temporarily unavailable. Please try again shortly."
    return "Could not reach Gemini. Check your internet connection."


def _make_result(status, answer, citations, retrieval, llm_called, citation_warning=False):
    return {
        "status": status,           # answered / partially_answered / not_found / empty_database
        "answer": answer,
        "citations": citations,     # built by our code, not by the model
        "citation_warning": citation_warning,
        "retrieval": retrieval,     # everything retrieved (for the evidence inspector)
        "llm_called": llm_called,
    }


def _call_model(user_prompt):
    """Send the prompt to Gemini. Retries temporary failures with growing waits."""
    client = get_client()

    for attempt in range(config.MAX_RETRIES + 1):
        try:
            response = client.models.generate_content(
                model=config.LLM_MODEL,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=prompt_templates.SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_schema=ModelAnswer,
                ),
            )
            return response.text
        except Exception as error:
            last_attempt = attempt == config.MAX_RETRIES
            if not _is_retryable(error) or last_attempt:
                raise RAGError(_llm_error_message(error)) from error

            wait_seconds = config.RETRY_BASE_DELAY * (2 ** attempt)
            print(f"  Temporary problem, retrying in {wait_seconds}s "
                  f"(attempt {attempt + 1} of {config.MAX_RETRIES})...")
            time.sleep(wait_seconds)


def _parse_answer(raw_text, chunk_count):
    """
    Check that Gemini's reply has the structure we asked for.
    Raises ValueError if it does not.
    Returns (status, answer, valid_source_numbers).
    """
    if not raw_text:
        raise ValueError("empty reply")

    text = raw_text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)   # remove code fences if present
    data = json.loads(text)                                  # raises ValueError if not JSON

    if not isinstance(data, dict):
        raise ValueError("reply is not a JSON object")

    status = data.get("status")
    answer = data.get("answer")
    sources = data.get("sources_used")

    if status not in VALID_STATUSES:
        raise ValueError("invalid status")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("missing answer")
    if not isinstance(sources, list):
        raise ValueError("missing sources_used")

    # Keep only chunk numbers that really exist (the model could invent one)
    valid = sorted({n for n in sources if isinstance(n, int) and 1 <= n <= chunk_count})
    return status, answer.strip(), valid


def _ask_model(question, chunks):
    """Ask Gemini and validate the reply. Tries twice if the reply is malformed."""
    user_prompt = prompt_templates.build_user_prompt(question, chunks)
    for _ in range(2):
        raw_text = _call_model(user_prompt)
        try:
            return _parse_answer(raw_text, len(chunks))
        except ValueError:
            continue
    raise RAGError("The model returned an unreadable answer. Please try again.")


def _build_citations(source_numbers, chunks):
    """Citations come from OUR retrieved data, never from model-written text."""
    citations = []
    for number in source_numbers:
        chunk = chunks[number - 1]
        citations.append(
            {
                "number": number,
                "file_name": chunk["metadata"]["file_name"],
                "page_number": chunk["metadata"]["page_number"],
                "score": chunk["score"],
                "text": chunk["text"],
            }
        )
    return citations


def answer_question(question, top_k=None, min_score=None):
    """
    Answer one question from the indexed documents.
    Raises RAGError, EmbeddingError or VectorStoreError when something fails.
    """
    question = (question or "").strip()
    if not question:
        raise RAGError("Please type a question.")

    retrieval = retrieve(question, top_k=top_k, min_score=min_score)

    # Guard 1: nothing indexed, or nothing relevant -> do not even call Gemini
    if not retrieval["results"]:
        return _make_result("empty_database", prompt_templates.EMPTY_DB_MESSAGE,
                            [], retrieval, llm_called=False)
    if not retrieval["has_relevant"]:
        return _make_result("not_found", prompt_templates.NOT_FOUND_MESSAGE,
                            [], retrieval, llm_called=False)

    # Guard 2: Gemini sees only the relevant chunks and must stay inside them
    chunks = retrieval["relevant_results"]
    status, answer, source_numbers = _ask_model(question, chunks)

    citations = _build_citations(source_numbers, chunks)
    citation_warning = status != "not_found" and not citations
    return _make_result(status, answer, citations, retrieval,
                        llm_called=True, citation_warning=citation_warning)


# ---------- Manual test: python rag_chain.py "your question" ----------
if __name__ == "__main__":
    import sys

    from embedding_manager import EmbeddingError
    from vector_store import VectorStoreError

    if len(sys.argv) < 2:
        print('Usage: python rag_chain.py "your question"')
        sys.exit(1)

    try:
        result = answer_question(" ".join(sys.argv[1:]))
    except (RAGError, EmbeddingError, VectorStoreError) as error:
        print("ERROR:", error)
        sys.exit(1)

    top_score = result["retrieval"]["top_score"]
    print(f"Status       : {result['status']}")
    print(f"Gemini called: {'yes' if result['llm_called'] else 'no'}")
    print(f"Top score    : {top_score:.3f}" if top_score is not None else "Top score    : -")
    print(f"\nAnswer:\n{result['answer']}\n")

    if result["citations"]:
        print("Sources:")
        for c in result["citations"]:
            print(f"  [{c['number']}] {c['file_name']}, page {c['page_number']} "
                  f"(score {c['score']:.3f})")
    elif result["citation_warning"]:
        print("Sources: could not be identified for this answer.")

