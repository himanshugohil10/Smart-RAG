import os
import re

import certifi
from dotenv import load_dotenv

# Load environmental variables from .env file before configuring network clients.
load_dotenv()


def configure_tls_certificates():
    certifi_bundle = certifi.where()
    os.environ.setdefault("SSL_CERT_FILE", certifi_bundle)
    os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi_bundle)
    os.environ.setdefault("CURL_CA_BUNDLE", certifi_bundle)

    try:
        import truststore

        truststore.inject_into_ssl()
    except Exception:
        pass


configure_tls_certificates()
os.environ["HF_HUB_READ_TIMEOUT"] = "60"

import numpy as np
import pandas as pd
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

documents = []
doc_embeddings = None
bm25 = None
embedding_model = None
reranker_model = None
client = None


# ==========================================
# 1. RESOURCE CACHING (Loads models once)
# ==========================================
@st.cache_resource
def load_models():
    embedding_model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return embedding_model, reranker_model


def ensure_models():
    global embedding_model, reranker_model
    if embedding_model is None or reranker_model is None:
        embedding_model, reranker_model = load_models()
    return embedding_model, reranker_model


@st.cache_resource
def load_groq_client(api_key):
    return Groq(api_key=api_key)


def ensure_client():
    global client
    if client is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY not found in your .env file or environment.")
        client = load_groq_client(api_key)
    return client


# ==========================================
# 2. DATA PROCESSING & CACHING
# ==========================================
@st.cache_data
def process_pdf(uploaded_file, chunk_size=800, chunk_overlap=150):
    """Parses PDF and splits it using a context-aware paragraph approach."""
    reader = PdfReader(uploaded_file)
    full_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n"

    # Context-Aware Chunking (Fixes the "missing info" bug)
    paragraphs = re.split(r"\n\s*\n", full_text)
    chunks = []
    current_chunk = ""

    for para in paragraphs:
        para = para.strip().replace("\n", " ")
        if not para:
            continue

        if len(current_chunk) + len(para) < chunk_size:
            current_chunk += para + "\n\n"
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            # Handle massive paragraphs that exceed chunk size alone
            if len(para) > chunk_size:
                start = 0
                while start < len(para):
                    end = start + chunk_size
                    chunks.append(para[start:end].strip())
                    start += chunk_size - chunk_overlap
                current_chunk = ""
            else:
                current_chunk = para + "\n\n"

    if current_chunk:
        chunks.append(current_chunk.strip())

    return [c for c in chunks if len(c) > 50]


@st.cache_resource
def create_indexes(documents):
    """Generates embeddings and BM25 index once per document drop."""
    active_embedding_model, _ = ensure_models()
    doc_embeddings = active_embedding_model.encode(documents, show_progress_bar=False)
    tokenized_corpus = [doc.lower().split(" ") for doc in documents]
    bm25 = BM25Okapi(tokenized_corpus)
    return doc_embeddings, bm25


# ==========================================
# 3. PIPELINE LOGIC
# ==========================================
def expand_query(query):
    """Uses Groq to rewrite the query with synonyms to improve retrieval match rates."""
    prompt = f"""You are a search query optimization system. Rewrite the following user query to be highly optimized for a document retrieval system. 
Include relevant synonyms and broader concepts that might be used in a document to answer this query. 
Do NOT answer the question. ONLY output the optimized search string.

User Query: {query}
Optimized Query:"""

    try:
        completion = ensure_client().chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        return completion.choices[0].message.content.strip()
    except Exception:
        return query  # Fallback to original query if API fails


def run_mrag_pipeline(original_query, expanded_query, top_k_search, top_p_rerank):
    active_embedding_model, active_reranker_model = ensure_models()

    # Step A: Dense Vector Search (Using the Expanded Query)
    query_emb = active_embedding_model.encode([expanded_query])[0]
    scores = np.dot(doc_embeddings, query_emb)
    norms = np.linalg.norm(doc_embeddings, axis=1) * np.linalg.norm(query_emb)
    cos_sim = scores / np.maximum(norms, 1e-9)
    vector_top_indices = np.argsort(cos_sim)[::-1][:top_k_search]

    # Step B: Sparse Keyword Search (BM25) (Using the Expanded Query)
    tokenized_query = expanded_query.lower().split(" ")
    bm25_scores = bm25.get_scores(tokenized_query)
    bm25_top_indices = np.argsort(bm25_scores)[::-1][:top_k_search]

    # Step C: Unique De-duplicated Combination
    combined_indices = list(set(list(vector_top_indices) + list(bm25_top_indices)))
    candidate_docs = [documents[i] for i in combined_indices]

    # Track the origins for visual validation
    origins = []
    for idx in combined_indices:
        if idx in vector_top_indices and idx in bm25_top_indices:
            origins.append("Both")
        elif idx in vector_top_indices:
            origins.append("Vector Only")
        else:
            origins.append("BM25 Only")

    # Step D: Cross-Encoder Evaluation (Score against the ORIGINAL exact query)
    pairs = [[original_query, doc] for doc in candidate_docs]
    rerank_scores = active_reranker_model.predict(pairs)

    # Consolidate into a structured dataframe for analysis
    results_df = pd.DataFrame(
        {
            "Chunk Text": candidate_docs,
            "Rerank Score": rerank_scores,
            "Source Stream": origins,
        }
    ).sort_values(by="Rerank Score", ascending=False).reset_index(drop=True)

    # Slice top P elements
    final_top_docs = results_df["Chunk Text"].head(top_p_rerank).tolist()

    return final_top_docs, results_df


def _chunk_retrieval_text(chunk):
    return (
        f"Document: {chunk['filename']}\n"
        f"Level: {chunk['level']}\n"
        f"Uploaded By: {chunk['uploaded_by']}\n"
        f"Content:\n{chunk['text']}"
    )


def _rank_chunk_scope(original_query, expanded_query, chunks, top_k_search):
    if not chunks:
        return pd.DataFrame(
            columns=[
                "Chunk",
                "Chunk Text",
                "Rerank Score",
                "Source Stream",
                "Document ID",
                "Filename",
                "Level",
            ]
        )

    active_embedding_model, active_reranker_model = ensure_models()
    retrieval_texts = [_chunk_retrieval_text(chunk) for chunk in chunks]
    chunk_embeddings = active_embedding_model.encode(retrieval_texts, show_progress_bar=False)
    tokenized_corpus = [text.lower().split(" ") for text in retrieval_texts]
    chunk_bm25 = BM25Okapi(tokenized_corpus)

    query_emb = active_embedding_model.encode([expanded_query])[0]
    scores = np.dot(chunk_embeddings, query_emb)
    norms = np.linalg.norm(chunk_embeddings, axis=1) * np.linalg.norm(query_emb)
    cos_sim = scores / np.maximum(norms, 1e-9)
    vector_top_indices = np.argsort(cos_sim)[::-1][:top_k_search]

    tokenized_query = expanded_query.lower().split(" ")
    bm25_scores = chunk_bm25.get_scores(tokenized_query)
    bm25_top_indices = np.argsort(bm25_scores)[::-1][:top_k_search]

    combined_indices = list(set(list(vector_top_indices) + list(bm25_top_indices)))
    candidate_chunks = [chunks[i] for i in combined_indices]
    candidate_texts = [retrieval_texts[i] for i in combined_indices]

    origins = []
    for idx in combined_indices:
        if idx in vector_top_indices and idx in bm25_top_indices:
            origins.append("Both")
        elif idx in vector_top_indices:
            origins.append("Vector Only")
        else:
            origins.append("BM25 Only")

    pairs = [[original_query, text] for text in candidate_texts]
    rerank_scores = active_reranker_model.predict(pairs)

    return (
        pd.DataFrame(
            {
                "Chunk": candidate_chunks,
                "Chunk Text": candidate_texts,
                "Rerank Score": rerank_scores,
                "Source Stream": origins,
                "Document ID": [chunk["document_id"] for chunk in candidate_chunks],
                "Filename": [chunk["filename"] for chunk in candidate_chunks],
                "Level": [chunk["level"] for chunk in candidate_chunks],
            }
        )
        .sort_values(by="Rerank Score", ascending=False)
        .reset_index(drop=True)
    )


def run_multi_document_mrag_pipeline(
    original_query,
    expanded_query,
    chunks,
    top_k_search=10,
    top_p_rerank=8,
    per_document_chunks=3,
):
    global_ranked = _rank_chunk_scope(original_query, expanded_query, chunks, top_k_search)
    selected_rows = []
    seen_chunk_ids = set()

    def add_rows(rows):
        for _, row in rows.iterrows():
            chunk_id = row["Chunk"]["id"]
            if chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk_id)
            selected_rows.append(row)

    add_rows(global_ranked.head(top_p_rerank))

    chunks_by_document = {}
    for chunk in chunks:
        chunks_by_document.setdefault(chunk["document_id"], []).append(chunk)

    if len(chunks_by_document) > 1:
        for document_chunks in chunks_by_document.values():
            document_ranked = _rank_chunk_scope(
                original_query,
                expanded_query,
                document_chunks,
                min(top_k_search, len(document_chunks)),
            )
            add_rows(document_ranked.head(per_document_chunks))

    selected_df = pd.DataFrame(selected_rows)
    if selected_df.empty:
        return [], selected_df

    selected_df = selected_df.sort_values(
        by=["Document ID", "Rerank Score"], ascending=[True, False]
    ).reset_index(drop=True)
    final_chunks = selected_df["Chunk"].tolist()

    return final_chunks, selected_df


def generate_answer(user_query, verified_chunks):
    # Build prompt using context windows
    context = "\n\n".join(
        [f"--- Chunk {i + 1} ---\n{text}" for i, text in enumerate(verified_chunks)]
    )
    prompt = f"""You are a precise, data-driven AI assistant. Answer the query based ONLY on the provided context chunks.
If the answer is not contained in the context, explicitly state "I don't have enough information." Do not hallucinate outside knowledge.

Context:
{context}

Query: {user_query}

Answer:"""

    completion = ensure_client().chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    return completion.choices[0].message.content


def generate_multi_document_answer(user_query, selected_chunks):
    context_blocks = []
    for index, chunk in enumerate(selected_chunks, start=1):
        context_blocks.append(
            f"""--- Source {index} ---
Document: {chunk['filename']}
Level: {chunk['level']}
Uploaded By: {chunk['uploaded_by']}
Content:
{chunk['text']}"""
        )

    context = "\n\n".join(context_blocks)
    prompt = f"""You are a precise, data-driven AI assistant for multi-document Q&A.
Answer the query using ONLY the provided sources.
For comparison questions, compare across all documents represented in the sources and name the documents you are comparing.
If the provided sources do not contain enough information for a specific point, say exactly what is missing. Do not hallucinate outside knowledge.

Context:
{context}

Query: {user_query}

Answer:"""

    completion = ensure_client().chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    return completion.choices[0].message.content


def run_standalone_app():
    st.set_page_config(page_title="Universal mRAG Pipeline", layout="wide")
    st.title("Advanced mRAG Pipeline (Hybrid + Reranking)")
    st.caption(
        "A high-precision retrieval framework with Query Expansion and Context-Aware Chunking."
    )

    try:
        ensure_client()
    except RuntimeError as exc:
        st.error(str(exc))
        st.stop()

    # ==========================================
    # SIDEBAR: File Upload & Constraints
    # ==========================================
    with st.sidebar:
        st.header("Document Ingestion")
        uploaded_file = st.file_uploader("Upload your document (PDF)", type=["pdf"])

        st.markdown("---")
        st.header("Pipeline Tuning")
        top_k = st.slider(
            "Initial Search Pool Size (K per stream)", min_value=3, max_value=15, value=6
        )
        top_p = st.slider(
            "Final Chunks Passed to LLM (P Chunks)", min_value=1, max_value=6, value=3
        )

    # Stop app execution if no file is present
    if not uploaded_file:
        st.info("Please upload a PDF file in the sidebar to initialize the pipeline.")
        st.stop()

    # Build indexes from the uploaded document
    global documents, doc_embeddings, bm25
    documents = process_pdf(uploaded_file)
    st.sidebar.success(
        f"Successfully chunked PDF into {len(documents)} context-aware snippets."
    )
    doc_embeddings, bm25 = create_indexes(documents)

    # ==========================================
    # 4. USER INTERFACE & QUERY INTERACTION
    # ==========================================
    user_query = st.text_input(
        "Ask a question about your uploaded document:",
        placeholder="e.g., Explain the core methodology or specific metrics...",
    )

    if user_query:
        with st.spinner("Optimizing query and executing hybrid retrieval..."):
            # Expand the query first to catch missing keywords in the PDF
            optimized_query = expand_query(user_query)
            verified_chunks, metric_dataframe = run_mrag_pipeline(
                user_query, optimized_query, top_k, top_p
            )

        # Execution layout using split workspace columns
        col1, col2 = st.columns([3, 2])

        with col1:
            st.subheader("Generated Answer")
            st.caption(f"**Backend Search Query:** *{optimized_query}*")

            try:
                st.markdown(generate_answer(user_query, verified_chunks))
            except Exception as e:
                st.error(f"Failed to fetch completion from Groq API: {e}")

            st.markdown("---")
            st.subheader("Context Sent to LLM")
            for idx, text in enumerate(verified_chunks):
                with st.expander(f"Verified Chunk {idx + 1}"):
                    st.write(text)

        with col2:
            st.subheader("Reranker Diagnostics")
            st.caption(
                "This visualization proves how your Cross-Encoder separates the noise from the relevant facts."
            )

            # Map out continuous ranking metrics using a chart
            chart_df = metric_dataframe.copy()
            chart_df["Truncated Text"] = chart_df["Chunk Text"].apply(
                lambda x: x[:40] + "..."
            )

            # Plot relevance scores grouped by search origin
            st.bar_chart(
                data=chart_df,
                x="Truncated Text",
                y="Rerank Score",
                color="Source Stream",
                use_container_width=True,
            )

            st.subheader("Candidate Evaluation Log")
            st.dataframe(
                metric_dataframe[["Rerank Score", "Source Stream", "Chunk Text"]],
                use_container_width=True,
                column_config={
                    "Rerank Score": st.column_config.NumberColumn(format="%.4f"),
                    "Chunk Text": st.column_config.TextColumn(width="large"),
                },
            )


if __name__ == "__main__":
    run_standalone_app()
