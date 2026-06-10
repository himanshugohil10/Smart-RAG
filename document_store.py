from datetime import datetime, timezone
from uuid import uuid4

import streamlit as st

import app


class RuntimeDocumentStore:
    def __init__(self):
        self.documents = {}
        self.chunks = []

    def ingest_document(self, uploaded_file, level, uploaded_by):
        uploaded_file.seek(0)
        chunks = app.process_pdf(uploaded_file)
        document_id = str(uuid4())
        uploaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

        metadata = {
            "id": document_id,
            "filename": uploaded_file.name,
            "level": level,
            "uploaded_by": uploaded_by,
            "uploaded_at": uploaded_at,
            "chunk_count": len(chunks),
        }
        self.documents[document_id] = metadata

        for index, text in enumerate(chunks):
            self.chunks.append(
                {
                    "id": f"{document_id}:{index}",
                    "document_id": document_id,
                    "filename": uploaded_file.name,
                    "level": level,
                    "uploaded_by": uploaded_by,
                    "uploaded_at": uploaded_at,
                    "text": text,
                }
            )

        return metadata

    def list_documents(self, levels=None):
        allowed_levels = set(levels or [])
        documents = list(self.documents.values())
        if allowed_levels:
            documents = [doc for doc in documents if doc["level"] in allowed_levels]
        return sorted(documents, key=lambda doc: doc["uploaded_at"], reverse=True)

    def delete_document(self, document_id):
        if document_id not in self.documents:
            return False
        del self.documents[document_id]
        self.chunks = [
            chunk for chunk in self.chunks if chunk["document_id"] != document_id
        ]
        return True

    def get_chunks_for_levels(self, levels):
        allowed_levels = set(levels)
        return [chunk for chunk in self.chunks if chunk["level"] in allowed_levels]

    def resolve_sources(self, scoped_chunks, selected_texts):
        sources = []
        used_chunk_ids = set()

        for text in selected_texts:
            match = None
            for chunk in scoped_chunks:
                if chunk["id"] not in used_chunk_ids and chunk["text"] == text:
                    match = chunk
                    break

            if match:
                used_chunk_ids.add(match["id"])
                sources.append(match)
            else:
                sources.append(
                    {
                        "filename": "Unknown",
                        "level": "Unknown",
                        "uploaded_by": "Unknown",
                        "uploaded_at": "Unknown",
                        "text": text,
                    }
                )

        return sources


@st.cache_resource
def get_store():
    return RuntimeDocumentStore()
