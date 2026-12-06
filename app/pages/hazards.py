# ===== pages/hazards.py: THE ROAD HAZARDS PAGE =====
# Anyone can see approved hazards on the map. Logged-in users can report a hazard and follow its status.
# Reports are saved in the database (db.py) as 'pending' until an administrator approves or rejects them.
import math

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

import auth
import db
import journey as J

DANGER_COLOURS = {"Low": "#d99a00", "Medium": "#d9621a", "High": "#c8102e"}
STATUS_BADGE = {"pending": ":orange-badge[Waiting for review]", "approved": ":green-badge[Approved, on the map]",
                "rejected": ":gray-badge[Not approved]", "resolved": ":blue-badge[Fixed]"}

user = auth.current_user()
st.title("Road Hazards")
st.write("Hazards reported by users and checked by an administrator: potholes, broken street lights, dangerous junctions "
         "and more. They complement the collision data, which only records crashes after they happen.")

# ---------- where to look: town, then a part of it ----------
live = db.list_hazards(status="approved")
m = st.columns(3)
m[0].metric("Hazards on the map", len(live))
m[1].metric("High danger", sum(h["danger"] == "High" for h in live))
m[2].metric("Fixed so far", len(db.list_hazards(status="resolved")))

ALL_GB = "All of Great Britain"
OTHER = "Somewhere else (type a place or postcode)"
towns = sorted({n.title().replace("Upon", "upon"): c for n, c in J.TOWNS.items()}.items())
names = [t for t, _ in towns]
c1, c2 = st.columns(2)
town = c1.selectbox("Town or city", [ALL_GB] + names + [OTHER], index=1 + names.index("London"), key="hz_town")
centre, zoom, area = (54.2, -2.6), 6, None                      # whole of Great Britain
if town == OTHER:
    typed = c2.text_input("Place or postcode", placeholder="e.g. Bodmin or PL31 2AB", key="hz_typed")
    if typed:
        try:
            found = J.geocode(typed)
        except Exception:
            found = None
        if found is None or J.in_northern_ireland(found[0], found[1]):
            st.error(f"Couldn't find “{typed}” in Great Britain. Try a town, city or full postcode.")
        else:
            centre, zoom, area = (found[0], found[1]), 14, found[2].split(",")[0]
elif town != ALL_GB:
    tlat, tlon = dict(towns)[town]
    if town == "London":
        parts = {d.title().replace("Upon", "upon").replace("Of", "of"): c for d, c in sorted(J.LONDON_DISTRICTS.items())}
    else:                                                      # no district list: the centre and the eight directions
        k_lat, k_lon = 3 / 111, 3 / (111 * math.cos(math.radians(tlat)))
        parts = {f"{town} centre": (tlat, tlon)}
        for name, (dy, dx) in {"North": (1, 0), "North-east": (0.7, 0.7), "East": (0, 1), "South-east": (-0.7, 0.7),
                               "South": (-1, 0), "South-west": (-0.7, -0.7), "West": (0, -1), "North-west": (0.7, -0.7)}.items():
            parts[f"{name} {town} (about 3 km out)"] = (tlat + dy * k_lat, tlon + dx * k_lon)
    area = c2.selectbox("Area of London" if town == "London" else "Part of town", list(parts), key=f"hz_area_{town}")
    centre, zoom = parts[area], 14
can_pin = bool(user) and town != ALL_GB and area is not None

# ---------- one map: approved hazards, plus the spot the user clicks for a new report ----------
types = st.multiselect("Show these types", db.HAZARD_TYPES, default=db.HAZARD_TYPES)
shown = [h for h in live if h["category"] in types and h["lat"] is not None]
pin_key = f"hz_pin_{town}_{area}"
fmap = folium.Map(location=centre, zoom_start=zoom,
                  tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
                  attr="Tiles © Esri")
for h in shown:
    folium.CircleMarker([h["lat"], h["lon"]], radius=9, color="white", weight=2, fill=True, fill_opacity=0.9,
                        fill_color=DANGER_COLOURS[h["danger"]],
                        tooltip=f"<b>{h['category']}</b> ({h['danger']} danger)<br>{h['town']}"
                                + (f", {h['location_detail']}" if h["location_detail"] else "")
                                + f"<br>{h['description'][:120]}").add_to(fmap)
if can_pin and st.session_state.get(pin_key):
    folium.Marker(st.session_state[pin_key], tooltip="Your new report",
                  icon=folium.Icon(color="blue", icon="map-marker")).add_to(fmap)
clicked = st_folium(fmap, height=460, use_container_width=True, returned_objects=["last_clicked"], key=f"map_{pin_key}")
if can_pin and clicked and clicked.get("last_clicked"):
    new_pin = (clicked["last_clicked"]["lat"], clicked["last_clicked"]["lng"])
    if new_pin != st.session_state.get(pin_key):
        st.session_state[pin_key] = new_pin
        st.rerun()
pin = st.session_state.get(pin_key) if can_pin else None
st.caption("Dots are approved hazards: orange = low, dark orange = medium, red = high danger, as judged by the person who "
           "reported it. Hover over a dot for details."
           + (" **Click the map to mark the exact spot of a new report** (blue pin)." if can_pin else ""))

# The list: hazards near the chosen place (within 25 km), or all of them for the whole country
if town != ALL_GB and area is not None:
    near = [h for h in shown if J.km_between(centre, (h["lat"], h["lon"])) <= 25]
    title = f"Hazards within 25 km of {area}"
else:
    near, title = shown, "All approved hazards"
st.markdown(f"**{title}** ({len(near)})")
if near:
    st.dataframe(pd.DataFrame([{"Type": h["category"], "Where": h["town"] + (f", {h['location_detail']}" if h["location_detail"] else ""),
                                "Danger": h["danger"], "Details": h["description"], "Reported": h["created_at"][:10]}
                               for h in near]), hide_index=True, width="stretch")
else:
    st.caption("No approved hazards here for these types.")

# ---------- report a hazard (logged-in users only) ----------
st.subheader("Report a hazard")
if not user:
    st.caption("Log in or register (under **Your account**) to report a hazard.")
elif not can_pin:
    st.info("Choose the town or city and the area above (or type a place), then click the map where the hazard is.")
else:
    st.markdown(f"Reporting a hazard in **{area}**" + (f", {town}" if town != OTHER and town not in area else "") + ". "
                + (f"Exact spot marked at {pin[0]:.5f}, {pin[1]:.5f}." if pin
                   else "No spot marked on the map, so the middle of the area will be used."))

    # 2. What: the details of the hazard
    with st.form("report_hazard", clear_on_submit=True):
        c1, c2 = st.columns(2)
        category = c1.selectbox("Type of hazard", db.HAZARD_TYPES)
        danger = c2.radio("How dangerous is it?", db.DANGER_LEVELS, index=1, horizontal=True)
        road = st.text_input("Road name or landmark (optional)", placeholder="e.g. Euston Road, near the station entrance")
        description = st.text_area("What is the problem?", placeholder="e.g. Deep pothole in the left lane, hard to see at night")
        sent = st.form_submit_button("Send report", type="primary")
    if sent:
        where_town = (area if town == OTHER else town) or ""
        problems = db.hazard_problems(category, description, where_town)
        if problems:
            st.error("Please " + ", ".join(dict.fromkeys(problems)) + ".")
        else:
            lat, lon = pin if pin else centre
            detail = ", ".join(x for x in [area if town != OTHER else None, road.strip()] if x)
            db.create_hazard(user["id"], category, description, where_town, detail or None, lat, lon, danger)
            st.success("Thank you. Your report has been sent and will appear on the map once an administrator approves it. "
                       "You'll get an alert under **My saved items** when it has been reviewed.")

# ---------- the user's own reports and their status ----------
if user:
    st.subheader("My reports")
    mine = db.list_hazards(user_id=user["id"])
    if not mine:
        st.caption("You haven't reported any hazards yet.")
    for h in mine:
        with st.container(border=True):
            c1, c2 = st.columns([5, 1])
            c1.markdown(f"**{h['category']}** · {h['town']}" + (f", {h['location_detail']}" if h["location_detail"] else "")
                        + f" · {h['danger']} danger  \n{STATUS_BADGE[h['status']]} "
                        + (f"Note from the administrator: _{h['admin_note']}_" if h["admin_note"] else "")
                        + f"  \n_{h['description']}_ · sent {h['created_at'][:10]}")
            if h["status"] == "pending" and c2.button("Withdraw", key=f"withdraw_{h['id']}"):
                db.withdraw_hazard(user["id"], h["id"])
                st.rerun()

st.caption("Reports describe what users have seen; they are checked by an administrator but not verified on site. "
           "In an emergency or for urgent road damage, contact the local council or call 999.")
