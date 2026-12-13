# ===== app.py: THE FRONT DOOR OF THE WEBSITE =====
# Run it with: streamlit run app/app.py
# It sets up the page, creates the database, checks alerts, builds the sidebar and the menu of pages.
from datetime import date

import streamlit as st

import auth
import db

# Browser tab title, icon and a wide layout
st.set_page_config(page_title="UK Road Safety Intelligence", page_icon="🛣️", layout="wide")

# Colours for the sidebar (blue background, white text, green for the open page)
st.markdown("""
<style>
[data-testid="stSidebar"] {background-color: #1d4f9c;}
[data-testid="stSidebar"] * {color: #ffffff;}
[data-testid="stSidebarNav"] a[aria-current="page"] {background-color: #00703c; border-radius: 8px;}
[data-testid="stSidebar"] button, [data-testid="stSidebar"] button * {color: #1d4f9c !important;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] a {color: #ffffff !important; text-decoration: underline;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
# Create the database tables once per server start (cached so it doesn't run on every click)
def setup_database():
    # Demo passwords are kept in the host's private Secrets settings (or .streamlit/secrets.toml on a laptop)
    def secret(name):
        try:
            return st.secrets.get(name)
        except Exception:                 # no secrets file: the demo accounts get random passwords
            return None
    db.init_db(admin_password=secret("ADMIN_PASSWORD"), demo_password=secret("DEMO_PASSWORD"))
    return True


# Run the setup and find out who is logged in (if anyone)
setup_database()
auth.refresh()
user = auth.current_user()

# Alerts: once per login, check the user's saved journeys for the coming week.
# Once per login: make alerts for the user's saved journeys in the next 7 days
if user and not st.session_state.get("alerts_checked"):
    db.create_alerts_for_upcoming(user["id"], date.today())
    st.session_state["alerts_checked"] = True

# Landing page: a visitor who is not logged in starts on Log in / Register and can choose
# 'Continue as guest' there. Until they do, no other page and no menu is shown.
if not user and not st.session_state.get("guest"):
    st.navigation([st.Page("pages/account.py", title="Log in / Register", icon=":material/person:", default=True)],
                  position="hidden").run()
    st.stop()

# The menu: every page anyone can use, grouped under 'Explore' and 'Your account'
dashboard = st.Page("pages/dashboard.py", title="Dashboard", icon=":material/dashboard:", default=True)
pages = {
    "Explore": [
        dashboard,
        st.Page("pages/journey.py", title="Journey Risk", icon=":material/route:"),
        st.Page("pages/accident_map.py", title="Accident Map", icon=":material/map:"),
        st.Page("pages/scenario_lab.py", title="Scenario Lab", icon=":material/science:"),
        st.Page("pages/explorer.py", title="Accident Explorer", icon=":material/query_stats:"),
        st.Page("pages/hazards.py", title="Road Hazards", icon=":material/warning:"),
        st.Page("pages/models.py", title="Model Performance", icon=":material/insights:"),
        st.Page("pages/reports.py", title="Reports & Method", icon=":material/description:"),
    ],
    "Your account": [st.Page("pages/account.py", title="Account" if user else "Log in / Register", icon=":material/person:")],
}
# Logged-in users also get 'My saved items'
if user:
    pages["Your account"].append(st.Page("pages/saved.py", title="My saved items", icon=":material/bookmark:"))
# Only administrators get the Admin panel
if auth.is_admin():
    pages["Admin"] = [st.Page("pages/admin.py", title="Admin panel", icon=":material/admin_panel_settings:")]

# Sidebar: site name, who is signed in, unread alerts and the log out button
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
    st.caption("© 2026 Sayam Uddin · University of Greenwich final year project · "
               "[MIT licence](https://github.com/sayam-135/road-safety-intelligence/blob/main/LICENSE) · "
               "[Source code and help](https://github.com/sayam-135/road-safety-intelligence)")

# Show the page the user picked from the menu (straight after 'Continue as guest' or logging in on the
# landing page, go to the Dashboard)
current = st.navigation(pages)
if st.session_state.pop("go_home", False):
    st.switch_page(dashboard)
current.run()
