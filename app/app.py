from datetime import date

import streamlit as st

import auth
import db

st.set_page_config(page_title="UK Road Safety Intelligence", page_icon="🛣️", layout="wide")

st.markdown("""
<style>
[data-testid="stSidebar"] {background-color: #1d4f9c;}
[data-testid="stSidebar"] * {color: #ffffff;}
[data-testid="stSidebarNav"] a[aria-current="page"] {background-color: #00703c; border-radius: 8px;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def setup_database():
    db.init_db()          # creates the tables and the demo accounts the first time
    return True


setup_database()
auth.refresh()
user = auth.current_user()

# Alerts: once per login, check the user's saved journeys for the coming week.
if user and not st.session_state.get("alerts_checked"):
    db.create_alerts_for_upcoming(user["id"], date.today())
    st.session_state["alerts_checked"] = True

pages = {
    "Explore": [
        st.Page("pages/dashboard.py", title="Dashboard", icon=":material/dashboard:", default=True),
        st.Page("pages/journey.py", title="Journey Risk", icon=":material/route:"),
        st.Page("pages/accident_map.py", title="Accident Map", icon=":material/map:"),
        st.Page("pages/scenario_lab.py", title="Scenario Lab", icon=":material/science:"),
        st.Page("pages/explorer.py", title="Accident Explorer", icon=":material/query_stats:"),
        st.Page("pages/models.py", title="Model Performance", icon=":material/insights:"),
        st.Page("pages/reports.py", title="Reports & Method", icon=":material/description:"),
    ],
    "Your account": [st.Page("pages/account.py", title="Account" if user else "Log in / Register", icon=":material/person:")],
}
if user:
    pages["Your account"].append(st.Page("pages/saved.py", title="My saved items", icon=":material/bookmark:"))
if auth.is_admin():
    pages["Admin"] = [st.Page("pages/admin.py", title="Admin panel", icon=":material/admin_panel_settings:")]

with st.sidebar:
    st.markdown("### UK Road Safety Intelligence")
    st.caption("STATS19 collisions in Great Britain, 2021–2025")
    if user:
        unread = len(db.list_notifications(user["id"], unread_only=True))
        st.markdown(f"Signed in as **{user['name']}** ({user['role']})")
        if unread:
            st.markdown(f"🔔 **{unread} new alert{'s' if unread > 1 else ''}**: see My saved items")
        if st.button("Log out"):
            auth.logout()
            st.rerun()
    else:
        st.caption("Browsing as a guest. Log in to save journeys and get alerts.")

st.navigation(pages).run()
