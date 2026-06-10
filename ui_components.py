import html

import streamlit as st

import auth

ROLE_COLORS = {
    auth.EXECUTIVE: "#b91c1c",
    auth.EMPLOYEE: "#1d4ed8",
    auth.USER: "#15803d",
}

LEVEL_LABELS = {
    auth.EXECUTIVE: "Executive",
    auth.EMPLOYEE: "Employee",
    auth.USER: "User",
}


def level_label(level):
    return LEVEL_LABELS.get(level, level.title())


def render_role_badge(role):
    color = ROLE_COLORS.get(role, "#374151")
    st.markdown(
        f"""
        <div style="
            display:inline-flex;
            align-items:center;
            border-radius:999px;
            padding:0.25rem 0.65rem;
            background:{color};
            color:white;
            font-size:0.78rem;
            font-weight:700;
            letter-spacing:0;
        ">{html.escape(role)}</div>
        """,
        unsafe_allow_html=True,
    )


def _toggle_key(level):
    return f"level_toggle_{level.lower()}"


def _sync_level_toggles(changed_level, allowed_levels):
    active = {
        level for level in allowed_levels if st.session_state.get(_toggle_key(level), False)
    }
    if not active:
        st.session_state[_toggle_key(changed_level)] = True
        active = {changed_level}
        st.warning("At least one level must remain selected.")
    st.session_state["active_levels"] = active


def render_level_toggles(user):
    role = user["role"]
    allowed_levels = auth.get_query_levels(role)

    if role == auth.USER:
        st.session_state["active_levels"] = {auth.USER}
        return {auth.USER}

    active_levels = set(st.session_state.get("active_levels") or allowed_levels)
    active_levels = active_levels.intersection(allowed_levels) or {allowed_levels[0]}
    st.session_state["active_levels"] = active_levels

    st.subheader("Retrieval Levels")
    for level in allowed_levels:
        st.session_state.setdefault(_toggle_key(level), level in active_levels)
        st.toggle(
            level_label(level),
            key=_toggle_key(level),
            on_change=_sync_level_toggles,
            args=(level, allowed_levels),
        )

    active = {
        level for level in allowed_levels if st.session_state.get(_toggle_key(level), False)
    }
    if not active:
        active = {allowed_levels[0]}
        st.session_state[_toggle_key(allowed_levels[0])] = True
    st.session_state["active_levels"] = active
    return active


def render_sources(sources):
    with st.expander("Sources"):
        if not sources:
            st.caption("No source chunks were used.")
            return

        for index, source in enumerate(sources, start=1):
            excerpt = source["text"].replace("\n", " ").strip()
            if len(excerpt) > 350:
                excerpt = excerpt[:347].rstrip() + "..."

            st.markdown(
                f"**{index}. {html.escape(source['filename'])}**  \n"
                f"Level: `{html.escape(source['level'])}`  \n"
                f"{html.escape(excerpt)}"
            )
