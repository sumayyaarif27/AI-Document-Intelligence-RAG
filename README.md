# DocuMind AI: Document Intelligence with RAG

Upload PDF documents and ask questions about them. Every answer is generated **only from the uploaded documents**, comes with **file and page citations**, and can be checked in an **evidence inspector** that shows exactly which text chunks were retrieved, their similarity scores, and what happened to each one.

Built with Python, Google Gemini (LLM and embeddings), ChromaDB, PyMuPDF and Streamlit.

## Screenshots

| Dashboard and chat | Answer with page citations |
|---|---|
| ![Dashboard](docs/screenshots/01-dashboard.png) | ![Answer with sources](docs/screenshots/02-answer-with-sources.png) |

| Evidence inspector | "Not found" instead of a guess |
|---|---|
| ![Evidence inspector](docs/screenshots/03-evidence-inspector.png) | ![Not found](docs/screenshots/04-not-found.png) |

## Features

- **Multi-PDF upload** with validation (file type, file signature, size limit, empty and unreadable files, password-protected files)
- **Page-aware processing:** text is extracted page by page, cleaned, split into overlapping chunks, embedded and stored with metadata (file name, page number, content hash)
- **Semantic search** over a persistent ChromaDB collection, with configurable top-K and similarity threshold
- **Grounded answers** from Gemini, returned as validated JSON (status, answer, chunk numbers). The model must say "not found" instead of guessing
- **Citations built by code, not by the model:** the model only names chunk numbers; file names and page numbers come from the retrieval metadata, and invalid numbers are dropped
- **Chat with follow-up questions** ("Do I need a certificate for it?") using query rewriting
- **Evidence inspector** for every answer: retrieved chunks, scores, and whether each was cited, sent to the model, or dropped
- **Document management:** duplicate detection (SHA-256 of the file content), delete one document with all its vectors, clear everything
- **Dashboard:** document count, chunk count, vector database status, questions asked, recent questions
- **Error handling:** retries with exponential backoff for rate limits and server errors, friendly messages for every failure type, no raw tracebacks shown to users

## How it works

```mermaid
flowchart TD
    A["PDF upload"] --> B["Validate and extract text per page (PyMuPDF)"]
    B --> C["Clean text"]
    C --> D["Split into overlapping chunks (1000 chars, 200 overlap)"]
    D --> E["Embed chunks (gemini-embedding-001)"]
    E --> F[("ChromaDB: persistent, cosine similarity")]

    Q["User question"] --> R["Rewrite follow-ups into standalone questions"]
    R --> S["Embed question"]
    S --> T["Vector search: top-K chunks"]
    F --> T
    T --> U{"Best score above threshold?"}
    U -- "No" --> V["Not found (no LLM call)"]
    U -- "Yes" --> W["Gemini answers from the chunks only (JSON output)"]
    W --> X["Validate JSON, map chunk numbers to file and page"]
    X --> Y["Answer + citations + evidence inspector"]
    V --> Y
```

1. **Chunking:** whole pages blur many topics into one vector, so pages are split into smaller chunks. Overlap keeps a fact intact when it sits on a chunk boundary.
2. **Embeddings:** text is turned into vectors so that questions and passages with the same *meaning* land close together, even with different words.
3. **Vector database:** ChromaDB stores vectors, text and metadata on disk, so documents survive restarts and are never re-embedded.
4. **Two-layer guard against made-up answers:** layer 1 is the similarity threshold (stops clearly unrelated questions before any LLM call); layer 2 is the prompt and schema (the model must answer `not_found` when the chunks do not contain the answer).

## Tech stack

| Part | Technology |
|---|---|
| Language | Python 3.12 |
| LLM | Google Gemini (`gemini-3.1-flash-lite`, set in `config.py`) |
| Embeddings | `gemini-embedding-001` (3072 dimensions) |
| Vector database | ChromaDB (persistent, cosine distance) |
| PDF processing | PyMuPDF |
| Chunking | own recursive splitter (`recursive_splitter.py`), see design decisions |
| UI | Streamlit |

## Project structure

```
app.py                 Streamlit interface (upload, dashboard, chat, evidence inspector)
config.py              All settings in one place (models, chunk size, thresholds, retries)
pdf_processor.py       PDF validation, text extraction per page, cleaning, content hash
recursive_splitter.py  Recursive text splitter with overlap
text_splitter.py       Splits pages into chunks and attaches metadata
embedding_manager.py   Gemini embeddings: batching, retries, error handling
vector_store.py        The only module that talks to ChromaDB
retriever.py           Question -> top-K chunks + relevance flag
prompt_templates.py    System prompt, untrusted-data tags, prompt-injection defences
rag_chain.py           Retrieve -> prompt -> Gemini -> validate -> citations
chat_manager.py        Chat history and follow-up question rewriting
evaluation/            Test questions, evaluation scripts and saved reports
.streamlit/config.toml Upload size limit
```

## Getting started

**Requirements:** Python 3.12 (3.14 is not recommended: some ChromaDB dependencies may lack wheels) and a free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/<your-username>/<repository-name>.git
cd <repository-name>

python -m venv venv
venv\Scripts\activate            # Windows PowerShell
# source venv/bin/activate       # macOS / Linux

python -m pip install -r requirements.txt
```

Create a file named `.env` in the project folder (use `.env.example` as the template):

```
GEMINI_API_KEY=your_api_key_here
```

Run the app:

```bash
python -m streamlit run app.py
```

Open http://localhost:8501, upload one or more PDFs in the sidebar, click **Process documents**, and start asking questions.

### Main settings (`config.py`)

| Setting | Default | Meaning |
|---|---|---|
| `LLM_MODEL` | `gemini-3.1-flash-lite` | Model that writes answers and rewrites follow-ups |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Model that creates vectors |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 1000 / 200 | Characters per chunk / shared between neighbours |
| `TOP_K` | 4 | Chunks retrieved per question |
| `MIN_SIMILARITY` | 0.60 | Below this score a chunk counts as not relevant |
| `MAX_PDF_SIZE_MB` | 50 | Largest accepted PDF |
| `MAX_RETRIES` | 4 | Retries (2, 4, 8, 16 seconds) for rate limits and server errors |

Top-K and the similarity threshold can also be changed live from the sidebar.

## Evaluation

Retrieval and answer quality were measured **separately**, on a synthetic 20-page company handbook with known answers (`evaluation/test_documents/northwind_handbook.pdf`) and 137 labelled questions (`evaluation/questions.json`):

| Question type | Count | What it tests |
|---|---|---|
| Answerable, one fact | 119 | Right chunk retrieved, right answer, right citation |
| Answerable, two facts on different pages | 6 | Multi-page retrieval and citations |
| Unanswerable (on topic, not in the document) | 8 | The model must say "not found" |
| Irrelevant (off topic) | 4 | Stopped by the similarity threshold |

### Retrieval quality (125 answerable questions, no LLM involved)

A chunk counts as relevant when it is on the correct page **and** contains the expected answer text.

| Chunk size / overlap | Chunks | Hit@1 | Hit@4 | Recall@4 | MRR |
|---|---|---|---|---|---|
| **1000 / 200 (used)** | 20 | 0.968 | 0.992 | 0.992 | 0.979 |
| 500 / 100 | 33 | 0.928 | 0.992 | 0.992 | 0.957 |
| 300 / 60 | 49 | 0.968 | 1.000 | 1.000 | 0.984 |

- Precision@4 is 0.26, but the ceiling is about 0.25 because each question has a single relevant chunk, so Hit@K, Recall@K and MRR are the informative metrics here.
- The differences between chunk sizes amount to one question (0.8%), which is noise, so the simplest setting was kept.
- The single miss ("Where can employees send policy questions?") is a vague question; the correct chunk ranked 5th.

### Similarity threshold

| Threshold | Answerable questions kept | Unanswerable rejected | Irrelevant rejected |
|---|---|---|---|
| 0.55 | 99.2% | 0% | 25% |
| **0.60 (used)** | **99.2%** | **0%** | **100%** |
| 0.65 | 92.8% | 37.5% | 100% |
| 0.70 | 58.4% | 87.5% | 100% |

Off-topic questions are separated cleanly, but on-topic questions whose answer is missing score almost like answerable ones (median 0.677 versus 0.708). **No threshold can tell them apart without losing correct answers**, which is why the LLM layer is needed to refuse them.

### End-to-end results (48 questions, real pipeline)

| Check | Result |
|---|---|
| Correct answer (expected facts present), single-fact | 30 / 30 |
| Correct citation page | 30 / 30 |
| Every number in the answer found in the retrieved text | 30 / 30 |
| Two-fact questions: both facts, both pages cited | 6 / 6 |
| Unanswerable questions correctly answered "not found" | 8 / 8 |
| Irrelevant questions correctly answered "not found" | 4 / 4 |
| Median / slowest time per question | 1.4 s / 5.8 s |

Six answers were also read by hand next to their source text.

### Read this before trusting the numbers

- The handbook is **synthetic** and every question is a close paraphrase of a sentence in it. Real documents and real questions are harder, so real-world accuracy will be lower.
- 48 questions with zero failures only shows that the true failure rate is probably below roughly 6%. It does not show 100% accuracy.
- "Correct answer" is a keyword check and "faithfulness" is a numeric-grounding proxy, not a human or LLM judge.
- Only 4 irrelevant questions were tested, and the highest scored 0.564 against a 0.60 threshold, so the margin is thin. A different document or embedding model needs a new calibration.

### Reproduce

```bash
copy evaluation\test_documents\northwind_handbook.pdf data\northwind_handbook.pdf
python evaluation/evaluate_retrieval.py     # embeddings only, about 3 minutes
python evaluation/evaluate_answers.py       # uses Gemini; needs ONLY the handbook indexed in the app
```

Reports are saved to `evaluation/retrieval_results.md` and `evaluation/answer_results.md`.

## Security and safety

- **API key:** read from `.env`, which is git-ignored; `.env.example` contains only a placeholder
- **Uploaded files:** saved under a random temporary name, validated (extension, `%PDF-` signature, size), processed and deleted immediately; the user's file name is never used on disk and is sanitised before display
- **Prompt injection:** document text is treated as untrusted data. It is wrapped in numbered tags, the system prompt forbids following instructions found inside it, attempts to close the tags are neutralised, and model output is escaped before display so it cannot create links, images or HTML. Citations never come from model text.
- **Tested:** a test PDF (`evaluation/test_documents/injection_test.pdf`) containing an instruction override, a forced link, a fake closing tag with a request for the system prompt, and a tracking-image markdown. For three questions the app returned the correct facts, ignored the injected instructions and revealed nothing.
- **Limit of that test:** one document, one model, one run. Prompt injection cannot be fully prevented, and a document that simply states a false fact will be believed.

## Design decisions and lessons learned

- **Citations from metadata, not from the model.** The model returns chunk numbers; code maps them to file and page. This makes invented citations impossible.
- **Two layers for "not found".** Measured, not assumed: the threshold stops off-topic questions, the LLM stops on-topic questions that the document cannot answer.
- **Own text splitter instead of LangChain.** On the development machine, a Windows Application Control policy blocked a native dependency (`uuid_utils`) of `langchain-core`. The recursive splitting algorithm was implemented directly, which also removed a heavy dependency.
- **Model names live in `config.py`.** Gemini models were retired or overloaded during development (404 and 503 errors). Smaller "lite" models were much more available than larger ones, and switching took one line.
- **Query rewriting has a failure mode.** Early tests showed the rewriter adding the previous topic to a new question; the prompt was tightened to add context only when the question contains a reference word or is a fragment. Very short questions with no subject still inherit the last topic.
- **Test data with known answers.** Because the evaluation document was generated from known facts, retrieval and answers can be scored automatically.

## Known limitations

- Text PDFs only: scanned documents (images) need OCR, which is not included. Tables and images are ignored.
- Chunks never cross page boundaries, so a fact split across two pages is split into two chunks.
- Tested mainly on English questions and documents.
- Gemini returns 503 errors under load. Retries help, but there is no automatic fallback to another model.
- Chat history lives in the browser session only and is not saved.
- Single-user local app with no authentication or deployment setup.
- Evaluation uses one synthetic document (see the caveats above).

## Future improvements

- Automatic fallback to a second model when the first is overloaded
- Hybrid search (keyword plus vector) and reranking for vague questions
- OCR for scanned PDFs and table-aware extraction
- Evaluation on real documents, with human review or an LLM judge for faithfulness
- Streaming answers and saved chat history
- User accounts, Docker image and cloud deployment

## Author

Sumayya Mahammad Arif
