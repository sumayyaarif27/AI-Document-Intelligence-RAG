"""
embedding_manager.py
Turns text into embedding vectors using the Gemini embedding model.
Handles batching, rate limits (with retries) and API errors.
"""

import math
import time

from google import genai
from google.genai import errors, types

import config


class EmbeddingError(Exception):
    """Raised when embeddings cannot be created. The message is safe to show to the user."""


# Temporary problems worth retrying: rate limit (429) and server-side trouble (5xx)
RETRYABLE_CODES = {429, 500, 502, 503, 504}

_client = None


def get_client():
    """Create the Gemini client once and reuse it."""
    global _client
    if _client is None:
        config.validate_config()
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


def _friendly_message(error):
    """Turn a raw API error into a short message for the user."""
    code = getattr(error, "code", None)
    if code == 429:
        return "Gemini rate limit reached. Please wait a minute and try again."
    if code in (401, 403):
        return "Gemini rejected the API key. Check GEMINI_API_KEY in your .env file."
    if code == 400:
        return "Gemini could not process this request. The API key may be invalid."
    if code in RETRYABLE_CODES:
        return "Gemini is temporarily unavailable. Please try again shortly."
    return "Could not reach the embedding service. Check your internet connection."


def _is_retryable(error):
    """Decide whether it is worth trying again."""
    if isinstance(error, errors.APIError):
        return getattr(error, "code", None) in RETRYABLE_CODES
    # Network problems (no internet, timeout) come from the httpx library
    return type(error).__module__.startswith(("httpx", "httpcore"))


def _embed_batch(texts, task_type):
    """Embed one batch of texts. Retries with growing waits if needed."""
    client = get_client()

    for attempt in range(config.MAX_RETRIES + 1):
        try:
            response = client.models.embed_content(
                model=config.EMBEDDING_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(task_type=task_type),
            )
            vectors = [item.values for item in (response.embeddings or [])]

            if len(vectors) != len(texts) or any(not v for v in vectors):
                raise EmbeddingError("Gemini returned an incomplete embedding response.")
            return vectors

        except EmbeddingError:
            raise
        except Exception as error:
            last_attempt = attempt == config.MAX_RETRIES
            if not _is_retryable(error) or last_attempt:
                raise EmbeddingError(_friendly_message(error)) from error

            wait_seconds = config.RETRY_BASE_DELAY * (2 ** attempt)
            print(f"  Temporary problem, retrying in {wait_seconds}s "
                  f"(attempt {attempt + 1} of {config.MAX_RETRIES})...")
            time.sleep(wait_seconds)


def embed_documents(texts, progress_callback=None):
    """
    Embed many document chunks. Returns a list of vectors in the same order.
    progress_callback(done, total) is optional (the UI will use it for a progress bar).
    """
    if not texts:
        raise EmbeddingError("There is no text to embed.")
    if any(not text or not text.strip() for text in texts):
        raise EmbeddingError("One of the text chunks is empty.")

    all_vectors = []
    batch_size = config.EMBEDDING_BATCH_SIZE

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        all_vectors.extend(_embed_batch(batch, "RETRIEVAL_DOCUMENT"))
        if progress_callback:
            progress_callback(len(all_vectors), len(texts))

    return all_vectors


def embed_query(question):
    """Embed one user question. Returns a single vector."""
    if not question or not question.strip():
        raise EmbeddingError("The question is empty.")
    return _embed_batch([question.strip()], "RETRIEVAL_QUERY")[0]


def cosine_similarity(vector_a, vector_b):
    """How close two vectors are in meaning. About 1 = very similar, near 0 = unrelated."""
    dot = sum(a * b for a, b in zip(vector_a, vector_b))
    norm_a = math.sqrt(sum(a * a for a in vector_a))
    norm_b = math.sqrt(sum(b * b for b in vector_b))
    return dot / (norm_a * norm_b)


# ---------- Manual test: python embedding_manager.py ----------
if __name__ == "__main__":
    sentences = [
        "Every full-time employee receives 18 days of paid annual leave per year.",
        "The notice period for resignation is 60 days after probation.",
        "Daily meal allowance during outstation travel is Rs. 800.",
    ]
    questions = [
        "How many vacation days do I get?",      # same meaning as sentence 1, different words
        "What is the capital of France?",        # unrelated to the documents
    ]

    try:
        sentence_vectors = embed_documents(sentences)
        print(f"Embedded {len(sentence_vectors)} sentences, "
              f"each vector has {len(sentence_vectors[0])} numbers.\n")

        for question in questions:
            question_vector = embed_query(question)
            print(f"Question: {question}")
            for sentence, vector in zip(sentences, sentence_vectors):
                score = cosine_similarity(question_vector, vector)
                print(f"   similarity {score:.3f}  |  {sentence}")
            print()

    except EmbeddingError as error:
        print("ERROR:", error)

