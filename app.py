"""
app.py
Streamlit interface: document upload, dashboard and chat.
The real work happens in the other modules; this file only draws the screen.
"""

import re
import logging
import uuid
from pathlib import Path

import streamlit as st

import config
from chat_manager import ChatManager
from embedding_manager import EmbeddingError, embed_documents
from pdf_processor import PDFProcessingError, process_pdf
from rag_chain import RAGError
from text_splitter import split_document
from vector_store import (
    VectorStoreError,
    add_chunks,
    clear_all,
    delete_document,
    document_exists,
    get_status,
    list_documents,
)

# This must be the first Streamlit command in the script
st.set_page_config(page_title="DocuMind AI", page_icon=":material/description:", layout="wide")

CUSTOM_CSS = """
<style>
.block-container { padding-top: 4rem; max-width: 1200px; }
.app-title { font-size: 2.1rem; font-weight: 700; margin-bottom: 0; }
.app-subtitle { opacity: 0.7; margin-top: 0.2rem; margin-bottom: 1.5rem; }
div[data-testid="stMetric"] {
    border: 1px solid rgba(128, 128, 128, 0.25);
    border-radius: 12px;
    padding: 14px 16px;
}
.source-chip {
    display: inline-block;
    padding: 2px 10px;
    margin: 2px 6px 2px 0;
    border-radius: 999px;
    border: 1px solid rgba(128, 128, 128, 0.4);
    font-size: 0.8rem;
}
</style>
"""


def init_state():
    """Create the values that must survive Streamlit's reruns."""
    if "chat" not in st.session_state:
        st.session_state.chat = ChatManager()
    st.session_state.setdefault("uploader_key", 0)
    st.session_state.setdefault("upload_report", [])
    st.session_state.setdefault("top_k", config.TOP_K)
    st.session_state.setdefault("min_score", float(config.MIN_SIMILARITY))


init_state()
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def safe_display_name(raw_name):
    """Keep only a harmless file name (no folders, no strange characters)."""
    name = Path(str(raw_name)).name
    name = re.sub(r"[^A-Za-z0-9._ -]", "_", name).strip(" .")[:100]
    if not name:
        name = "document.pdf"
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    return name


def ingest_uploaded_file(uploaded_file):
    """
    Run one uploaded PDF through the whole pipeline.
    Returns (status, message). status is "indexed", "duplicate" or "error".
    """
    display_name = safe_display_name(uploaded_file.name)
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = config.UPLOAD_DIR / f"{uuid.uuid4().hex}.pdf"   # the user's file name is never used on disk

    try:
        temp_path.write_bytes(uploaded_file.getvalue())
        document = process_pdf(temp_path)                       # validate, extract, clean
        document["file_name"] = display_name                    # show the real name, not the temp name

        if document_exists(document["file_hash"]):
            return "duplicate", f"{display_name}: already indexed, skipped."

        chunks = split_document(document)
        vectors = embed_documents([chunk["text"] for chunk in chunks])
        add_chunks(chunks, vectors)
        return "indexed", (f"{display_name}: {len(chunks)} chunks from "
                           f"{len(document['pages'])} pages.")

    except (PDFProcessingError, EmbeddingError, VectorStoreError) as error:
        return "error", f"{display_name}: " + str(error).replace(temp_path.name, display_name)
    except Exception:
        logging.exception("Unexpected error while processing an upload")
        return "error", f"{display_name}: unexpected problem while reading this file."
    finally:
        temp_path.unlink(missing_ok=True)                       # the PDF itself is not kept


def show_report():
    """Show the results of the last action once, then forget them."""
    for status, message in st.session_state.upload_report:
        if status in ("indexed", "removed"):
            st.success(message)
        elif status == "duplicate":
            st.warning(message)
        else:
            st.error(message)
    st.session_state.upload_report = []


with st.sidebar:
    st.header("Documents")
    show_report()

    uploads = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
    )

    if st.button("Process documents", type="primary", disabled=not uploads):
        report = []
        progress = st.progress(0.0, text="Starting...")
        for number, uploaded in enumerate(uploads):
            progress.progress(
                number / len(uploads),
                text=f"Processing {safe_display_name(uploaded.name)} ...",
            )
            report.append(ingest_uploaded_file(uploaded))
        progress.progress(1.0, text="Done")
        st.session_state.upload_report = report
        st.session_state.uploader_key += 1      # gives us a fresh, empty uploader
        st.rerun()


with st.sidebar:
    st.divider()
    try:
        documents = list_documents()
    except VectorStoreError as error:
        documents = []
        st.error(str(error))

    if not documents:
        st.caption("No documents indexed yet.")

    for doc in documents:
        box = st.container()
        box.markdown(
            f"**{doc['file_name']}**  \n{doc['page_count']} pages | {doc['chunk_count']} chunks"
        )
        if box.button("Remove", key=f"delete_{doc['file_hash']}",
                                icon=":material/delete:", help="Remove this document"):
            try:
                delete_document(doc["file_hash"])
                st.session_state.upload_report = [("removed", f"Removed {doc['file_name']}.")]
            except VectorStoreError as error:
                st.session_state.upload_report = [("error", str(error))]
            st.rerun()

    if documents:
        with st.popover("Clear all documents"):
            st.write("This removes every document and its chunks, and clears the chat.")
            if st.button("Yes, remove everything"):
                try:
                    clear_all()
                    st.session_state.chat.clear()
                    st.session_state.upload_report = [("removed", "All documents removed.")]
                except VectorStoreError as error:
                    st.session_state.upload_report = [("error", str(error))]
                st.rerun()

    st.divider()
    st.subheader("Retrieval settings")
    st.slider("Chunks to retrieve (top-K)", 1, 10, key="top_k")
    st.slider("Minimum similarity", 0.30, 0.90, step=0.01, key="min_score")
    st.caption("Higher similarity means stricter matching. Lower lets more chunks through.")


st.markdown('<p class="app-title">DocuMind AI</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="app-subtitle">Ask questions about your documents. Every answer is grounded '
    'in your PDFs and comes with page-level sources.</p>',
    unsafe_allow_html=True,
)



status = get_status()

metric_columns = st.columns(4)
metric_columns[0].metric("Documents", status["total_documents"] if status["ok"] else "-")
metric_columns[1].metric("Chunks", status["total_chunks"] if status["ok"] else "-")
metric_columns[2].metric("Vector database", "Ready" if status["ok"] else "Error")
questions_asked = sum(1 for message in st.session_state.chat.messages if message["role"] == "user")
metric_columns[3].metric("Questions asked", questions_asked)
st.caption(f"Language model: {config.LLM_MODEL}  |  Embeddings: {config.EMBEDDING_MODEL}")

if not status["ok"]:
    st.error(status["error"])
elif status["total_documents"] == 0:
    st.info("Upload a PDF from the sidebar to get started.")

recent_questions = st.session_state.chat.recent_questions(5)
with st.expander("Recent questions", expanded=True):
    if recent_questions:
        for recent in recent_questions:
            st.markdown("- " + recent)
    else:
        st.caption("Your recent questions will appear here.")


import html

STATUS_LABELS = {
    "answered": "Answered from your documents",
    "partially_answered": "Partially answered",
    "not_found": "Not found in your documents",
    "empty_database": "No documents uploaded yet",
}


def safe_text(text):
    """Model output is untrusted too: stop it from creating links, images or HTML."""
    for character in "[]<>":
        text = text.replace(character, "\\" + character)
    return text


def render_sources(result):
    """Source chips under an answer, built from our own citation data."""
    if result["citations"]:
        chips = " ".join(
            f'<span class="source-chip">[{c["number"]}] {html.escape(c["file_name"])} '
            f'- page {c["page_number"]}</span>'
            for c in result["citations"]
        )
        st.markdown(chips, unsafe_allow_html=True)
    elif result["citation_warning"]:
        st.warning("A source could not be identified for this answer. Please verify it yourself.")


def render_evidence(result):
    """Evidence inspector: every retrieved chunk, with its score and what happened to it."""
    retrieval = result["retrieval"]
    if not retrieval["results"]:
        return

    cited_texts = {citation["text"] for citation in result["citations"]}
    with st.expander(f"Evidence inspector ({len(retrieval['results'])} chunks retrieved)"):
        st.caption(
            f"top-K {retrieval['top_k']}  |  similarity threshold {retrieval['min_score']:.2f}  |  "
            f"best score {retrieval['top_score']:.3f}"
        )
        for rank, chunk in enumerate(retrieval["results"], start=1):
            meta = chunk["metadata"]
            if not chunk["is_relevant"]:
                outcome = "dropped (below threshold)"
            elif chunk["text"] in cited_texts:
                outcome = "cited in the answer"
            else:
                outcome = "sent to the model"
            st.markdown(
                f"**#{rank}  {meta['file_name']}  |  page {meta['page_number']}  |  "
                f"score {chunk['score']:.3f}  |  {outcome}**"
            )
            st.text(chunk["text"])


def render_message(message, question=""):
    """Draw one chat message (and, for answers, the sources and the evidence)."""
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(safe_text(message["content"]))
            return

        result = message["result"]
        st.caption(STATUS_LABELS.get(result["status"], result["status"]))
        st.markdown(safe_text(message["content"]))
        render_sources(result)
        if question and result["standalone_question"] != question:
            st.caption("Searched for: " + safe_text(result["standalone_question"]))
        render_evidence(result)


st.divider()
header_column, clear_column = st.columns([4, 1])
header_column.subheader("Ask your documents")
if st.session_state.chat.messages and clear_column.button("Clear conversation"):
    st.session_state.chat.clear()
    st.rerun()

previous_question = ""
for message in st.session_state.chat.messages:
    if message["role"] == "user":
        previous_question = message["content"]
    render_message(message, previous_question)

question = st.chat_input("Ask a question about your documents")
if question:
    with st.chat_message("user"):
        st.markdown(safe_text(question))
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your documents and writing an answer..."):
                st.session_state.chat.ask(
                    question,
                    top_k=st.session_state.top_k,
                    min_score=st.session_state.min_score,
                )
            st.rerun()      # redraw the page so the dashboard numbers update too
        except (RAGError, EmbeddingError, VectorStoreError) as error:
            st.error(str(error))
        except Exception:
            logging.exception("Unexpected error while answering a question")
            st.error("Something unexpected went wrong. Please try again.")

