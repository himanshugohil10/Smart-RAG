import html

import streamlit as st

st.set_page_config(layout="wide", page_title="RAG Access Control")

import app
import auth
import ui_components as ui
from document_store import get_store

TOP_K_SEARCH = 6
TOP_P_RERANK = 8
TOP_P_PER_DOCUMENT = 3
MAX_CONTEXT_CHUNKS = 8


def render_document_management(store, user):
    role = user["role"]
    upload_levels = auth.get_upload_levels(role)
    delete_levels = auth.get_delete_levels(role)

    with st.expander("Document Management", expanded=True):
        st.subheader("Upload")
        uploaded_file = st.file_uploader("Upload document", type=["pdf"])
        selected_level = st.selectbox(
            "Level",
            upload_levels,
            format_func=ui.level_label,
            disabled=not upload_levels,
        )

        if st.button("Upload", use_container_width=True, disabled=not uploaded_file):
            metadata = store.ingest_document(
                uploaded_file=uploaded_file,
                level=selected_level,
                uploaded_by=user["username"],
            )
            st.success(
                f"Uploaded {metadata['filename']} with {metadata['chunk_count']} chunks."
            )

        st.divider()
        st.subheader("Delete")
        documents = store.list_documents(delete_levels)

        if not documents:
            st.caption("No deletable documents available.")
            return

        for document in documents:
            document_id = document["id"]
            st.markdown(
                f"**{html.escape(document['filename'])}**  \n"
                f"Level: `{html.escape(document['level'])}`  \n"
                f"Uploaded by: `{html.escape(document['uploaded_by'])}`  \n"
                f"Uploaded at: `{html.escape(document['uploaded_at'])}`"
            )

            if st.session_state.get("confirm_delete") == document_id:
                st.warning("Are you sure? This cannot be undone.")
                confirm_col, cancel_col = st.columns(2)
                with confirm_col:
                    if st.button(
                        "Delete permanently",
                        key=f"confirm_delete_{document_id}",
                        use_container_width=True,
                    ):
                        store.delete_document(document_id)
                        st.session_state["confirm_delete"] = None
                        st.rerun()
                with cancel_col:
                    if st.button(
                        "Cancel",
                        key=f"cancel_delete_{document_id}",
                        use_container_width=True,
                    ):
                        st.session_state["confirm_delete"] = None
                        st.rerun()
            else:
                if st.button(
                    "Delete",
                    key=f"delete_{document_id}",
                    use_container_width=True,
                ):
                    st.session_state["confirm_delete"] = document_id
                    st.rerun()

            st.divider()


def render_answer(answer):
    with st.container(border=True):
        st.markdown(answer)


def run_query(store, question, active_levels):
    scoped_chunks = store.get_chunks_for_levels(active_levels)
    if not scoped_chunks:
        st.info("No documents available for the selected levels. Please upload documents first.")
        return

    optimized_query = app.expand_query(question)
    selected_chunks, _metric_dataframe = app.run_multi_document_mrag_pipeline(
        question,
        optimized_query,
        scoped_chunks,
        top_k_search=TOP_K_SEARCH,
        top_p_rerank=TOP_P_RERANK,
        per_document_chunks=TOP_P_PER_DOCUMENT,
    )
    selected_chunks = selected_chunks[:MAX_CONTEXT_CHUNKS]

    if not selected_chunks:
        st.info("No relevant document chunks were found for the selected levels.")
        return

    answer = app.generate_multi_document_answer(question, selected_chunks)

    st.subheader("Answer")
    render_answer(answer)
    ui.render_sources(selected_chunks)


def main():
    auth.init_session_state()

    if not st.session_state["user"]:
        auth.render_login_form()
        st.stop()

    user = st.session_state["user"]
    store = get_store()

    with st.sidebar:
        st.caption(f"Signed in as {user['username']}")
        ui.render_role_badge(user["role"])
        st.divider()
        auth.render_logout_button()
        st.divider()

        active_levels = ui.render_level_toggles(user)

        if user["role"] in {auth.EXECUTIVE, auth.EMPLOYEE}:
            st.divider()
            render_document_management(store, user)

    st.title("RAG Access Control")

    with st.form("query_form", clear_on_submit=False):
        question = st.text_input("Ask a question...")
        submitted = st.form_submit_button("Submit")

    if submitted:
        if not question.strip():
            st.warning("Please enter a question.")
            return

        active_levels = st.session_state.get("active_levels") or active_levels
        if user["role"] == auth.USER:
            active_levels = {auth.USER}

        with st.spinner("Retrieving and generating..."):
            try:
                run_query(store, question.strip(), active_levels)
            except Exception as exc:
                st.error(f"Failed to run the RAG pipeline: {exc}")


if __name__ == "__main__":
    main()
