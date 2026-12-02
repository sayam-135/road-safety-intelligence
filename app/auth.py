"""Who is logged in. The user is kept in Streamlit's session state (one per browser tab)."""
import streamlit as st

import db


def current_user():
    return st.session_state.get("user")


def is_admin():
    u = current_user()
    return bool(u and u["role"] == "admin")


def login(user):
    st.session_state["user"] = user
    st.session_state["alerts_checked"] = False


def logout():
    for key in ("user", "alerts_checked"):
        st.session_state.pop(key, None)


def refresh():
    """Reload the logged-in user from the database (after a profile or role change)."""
    u = current_user()
    if u:
        fresh = db.get_user(u["id"])
        if fresh:
            st.session_state["user"] = fresh
        else:
            logout()


def require_login(what="use this page"):
    if not current_user():
        st.info(f"Please log in to {what}.")
        st.page_link("pages/account.py", label="Log in or register", icon=":material/login:")
        st.stop()
    return current_user()


def require_admin():
    require_login("open the admin panel")
    if not is_admin():
        st.error("Only administrators can open this page.")
        st.stop()
    return current_user()
