# ===== pages/account.py: LOG IN / REGISTER, AND THE ACCOUNT PAGE =====
import streamlit as st

import auth
import db

VEHICLES = ["Car", "Motorcycle", "Van", "HGV", "Bus or coach"]
user = auth.current_user()

# Not logged in: show the 'Log in' and 'Register' tabs (passwords checked and hashed in db.py)
if not user:
    st.title("Log in or register")
    log_tab, reg_tab = st.tabs(["Log in", "Register"])
    with log_tab:
        with st.form("login"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Log in", type="primary"):
                found = db.check_login(username, password)
                if found:
                    auth.login(found)
                    st.session_state["go_home"] = not st.session_state.get("guest")   # from the landing page
                    st.rerun()
                st.error("Username or password is wrong.")
        st.caption("New here? Create an account on the Register tab.")
    with reg_tab:
        with st.form("register"):
            name = st.text_input("Your name")
            username = st.text_input("Choose a username")
            email = st.text_input("Email (optional)")
            password = st.text_input("Password", type="password", help="At least 8 characters, with a letter and a number.")
            confirm = st.text_input("Confirm password", type="password")
            if st.form_submit_button("Create account", type="primary"):
                problems = []
                if not name.strip() or not username.strip():
                    problems.append("Enter your name and a username.")
                elif not username.strip().isalnum():
                    problems.append("Usernames can only contain letters and numbers.")
                elif db.username_taken(username):
                    problems.append("That username is already taken.")
                weak = db.password_problems(password)
                if weak:
                    problems.append("Password needs " + ", ".join(weak) + ".")
                if password != confirm:
                    problems.append("The two passwords don't match.")
                if problems:
                    for p in problems:
                        st.error(p)
                else:
                    db.create_user(username, name, password, email=email or None)
                    auth.login(db.check_login(username, password))
                    st.session_state["go_home"] = not st.session_state.get("guest")   # from the landing page
                    st.success("Account created.")
                    st.rerun()
    # First visit: let people look around without an account
    if not st.session_state.get("guest"):
        st.divider()
        st.write("Just want to look around? Every page works without an account; you only need one to save "
                 "journeys and scenarios, get alerts and report road hazards.")
        if st.button("Continue as guest", icon=":material/arrow_forward:"):
            st.session_state["guest"] = True
            st.session_state["go_home"] = True
            st.rerun()
    st.stop()

# Logged in: profile details on the left, change password on the right, and log out
st.title("Account")
st.write(f"Signed in as **{user['username']}** · role: **{user['role']}** · member since {user['created_at'][:10]}")

left, right = st.columns(2)
with left:
    st.subheader("Profile")
    with st.form("profile"):
        name = st.text_input("Name", user["name"])
        email = st.text_input("Email", user["email"] or "")
        home = st.text_input("Home town", user["home_town"] or "", help="Used as the default start of a journey.")
        vehicle = st.selectbox("Usual vehicle", VEHICLES, index=VEHICLES.index(user["default_vehicle"] or "Car"))
        if st.form_submit_button("Save profile", type="primary"):
            db.update_profile(user["id"], name, email or None, home or None, vehicle)
            auth.refresh()
            st.success("Profile saved.")
with right:
    st.subheader("Change password")
    with st.form("password", clear_on_submit=True):
        current = st.text_input("Current password", type="password")
        new = st.text_input("New password", type="password")
        confirm = st.text_input("Confirm new password", type="password")
        if st.form_submit_button("Change password"):
            weak = db.password_problems(new)
            if not db.check_login(user["username"], current):
                st.error("Current password is wrong.")
            elif weak:
                st.error("New password needs " + ", ".join(weak) + ".")
            elif new != confirm:
                st.error("The new passwords don't match.")
            else:
                db.change_password(user["id"], new)
                st.success("Password changed.")

if st.button("Log out"):
    auth.logout()
    st.rerun()
