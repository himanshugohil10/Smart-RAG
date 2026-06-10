import json
from pathlib import Path

import streamlit as st

EXECUTIVE = "EXECUTIVE"
EMPLOYEE = "EMPLOYEE"
USER = "USER"

LEVELS = [EXECUTIVE, EMPLOYEE, USER]

USERS = {
    "alice": {"password": "exec123", "role": EXECUTIVE},
    "bob": {"password": "emp456", "role": EMPLOYEE},
    "carol": {"password": "user789", "role": USER},
}
# TODO: hash passwords

QUERY_LEVELS = {
    EXECUTIVE: [EXECUTIVE, EMPLOYEE, USER],
    EMPLOYEE: [EMPLOYEE, USER],
    USER: [USER],
}

UPLOAD_LEVELS = {
    EXECUTIVE: [EXECUTIVE, EMPLOYEE, USER],
    EMPLOYEE: [EMPLOYEE, USER],
    USER: [],
}

DELETE_LEVELS = {
    EXECUTIVE: [EXECUTIVE, EMPLOYEE, USER],
    EMPLOYEE: [EMPLOYEE, USER],
    USER: [],
}


def load_users():
    users_file = Path(__file__).with_name("users.json")
    if users_file.exists():
        with users_file.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    return USERS


def init_session_state():
    st.session_state.setdefault("user", None)
    st.session_state.setdefault("active_levels", set())
    st.session_state.setdefault("confirm_delete", None)


def get_query_levels(role):
    return QUERY_LEVELS.get(role, [])


def get_upload_levels(role):
    return UPLOAD_LEVELS.get(role, [])


def get_delete_levels(role):
    return DELETE_LEVELS.get(role, [])


def authenticate(username, password):
    user_record = load_users().get(username)
    if not user_record or user_record.get("password") != password:
        return None
    return {"username": username, "role": user_record["role"]}


def login(username, password):
    user = authenticate(username, password)
    if not user:
        return False
    st.session_state["user"] = user
    st.session_state["active_levels"] = set(get_query_levels(user["role"]))
    st.session_state["confirm_delete"] = None
    return True


def logout():
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()


def render_login_form():
    st.title("RAG Access Control")
    st.caption("Sign in to query authorised document levels.")

    with st.form("login_form", clear_on_submit=False):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Login", use_container_width=True)

    if submitted:
        if login(username.strip(), password):
            st.rerun()
        st.error("Invalid username or password.")


def render_logout_button():
    if st.button("Logout", use_container_width=True):
        logout()
