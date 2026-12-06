# ===== pages/saved.py: MY SAVED ITEMS (needs login) =====
from datetime import date, datetime, time

import streamlit as st

import auth
import db

# Stop with a message if nobody is logged in
user = auth.require_login("see your saved items")
st.title("My saved items")

# Alerts about saved journeys, with 'Mark all as read'
notes = db.list_notifications(user["id"])
unread = [n for n in notes if not n["is_read"]]
st.subheader("Alerts")
if not notes:
    st.caption("No alerts yet. Save a journey in the next 7 days and you'll be warned here if it looks busier or riskier than usual. "
               "You'll also get an alert here when an administrator reviews a hazard you reported.")
for n in notes[:10]:
    (st.warning if not n["is_read"] else st.info)(f"{n['message']}  \n_{n['created_at'][:16].replace('T', ' ')}_")
if unread and st.button("Mark all as read"):
    db.mark_all_read(user["id"])
    st.rerun()

# Saved journeys, each with open and delete buttons
st.subheader("Saved journeys")
journeys = db.list_journeys(user["id"])
if not journeys:
    st.caption("None yet. On Journey Risk, check a trip and press **Save this journey**.")
for j in journeys:
    with st.container(border=True):
        c1, c2, c3 = st.columns([4, 1, 1])
        travel = datetime.fromisoformat(f"{j['travel_date']}T{j['travel_time']}")
        past = travel.date() < date.today()
        change = j["forecast_change"] or 0
        word = (f"{-change:.0%} quieter" if change <= -0.05 else f"{change:.0%} busier" if change >= 0.05 else "about normal")
        c1.markdown(f"**{j['from_place']} → {j['to_place']}** · {travel:%a %d %b %Y, %H:%M}{' (past)' if past else ''}  \n"
                    f"Collision forecast: **{word}** than a normal weekday · highest fatal risk on **{j['worst_road']}** "
                    f"({j['worst_fatal_x']:.1f}× the average) · {j['vehicle']}, {j['weather'].lower()}")
        if c2.button("Open", key=f"open_{j['id']}"):
            st.session_state.update({"j_from": j["from_place"], "j_to": j["to_place"],
                                     "j_date": travel.date(), "j_time": travel.time(),
                                     "j_vehicle": j["vehicle"], "j_weather": j["weather"], "j_surface": j["surface"]})
            st.switch_page("pages/journey.py")
        if c3.button("Delete", key=f"del_j_{j['id']}"):
            db.delete_journey(user["id"], j["id"])
            st.rerun()

# Saved scenarios, each with open and delete buttons
st.subheader("Saved scenarios")
scenarios = db.list_scenarios(user["id"])
if not scenarios:
    st.caption("None yet. In the Scenario Lab, press **Save scenario** under a result.")
for s in scenarios:
    with st.container(border=True):
        c1, c2 = st.columns([5, 1])
        c1.markdown(f"**{s['name']}** · fatal {s['fatal_prob']:.2%} · killed or seriously injured {s['ksi_prob']:.1%}  \n"
                    f"_saved {s['created_at'][:16].replace('T', ' ')}_")
        if c2.button("Delete", key=f"del_s_{s['id']}"):
            db.delete_scenario(user["id"], s["id"])
            st.rerun()

# Hazards this user reported, with their status (full details on the Road Hazards page)
st.subheader("My hazard reports")
reports = db.list_hazards(user_id=user["id"])
if not reports:
    st.caption("None yet. On **Road Hazards**, use **Report a hazard**.")
for h in reports:
    st.markdown(f"- **{h['category']}** in {h['town']}: {db.STATUS_WORDS[h['status']]}")
if reports:
    st.page_link("pages/hazards.py", label="Open Road Hazards", icon=":material/warning:")
