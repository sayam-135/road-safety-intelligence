from datetime import date, datetime, time

import folium
import joblib
import pandas as pd
import shap
import streamlit as st
from streamlit_folium import st_folium

import auth
import charts
import core
import db
import journey as J
import report

FORECAST_COLOURS = {"Lower than usual": "#21894d", "Typical": "#d99a00", "Higher than usual": "#c8102e", "No data": "#8a96a8"}


@st.cache_resource
def load_models():
    bundle = core.load_bundle()
    fb = J.prepare_forecast_bundle(joblib.load(core.MODELS / "forecast_model.joblib"))
    return bundle, shap.TreeExplainer(bundle["model"]), fb


@st.cache_data
def load_files():
    presets = core.load_json("scenario_presets.json")
    return (presets, core.readable_labels(core.load_json("feature_labels.json", core.MODELS), presets),
            core.load_json("severity_metrics.json", core.MODELS), core.load_json("forecast_metrics.json", core.MODELS))


@st.cache_data(ttl=86400, show_spinner=False)
def find_place(name):
    return J.geocode(name)


@st.cache_data(ttl=86400, show_spinner=False)
def find_route(a, b):
    return J.get_route(a, b)


bundle, explainer, fb = load_models()
presets, labels, metrics, forecast_metrics = load_files()
OPT = presets["options"]
MY_VEHICLE = {"Car": "veh_car", "Motorcycle": "veh_motorcycle", "Van": "veh_van", "HGV": "veh_hgv", "Bus or coach": "veh_bus"}


def severity_colour(x):
    return "#21894d" if x < 0.8 else "#d99a00" if x < 1.5 else "#c8102e"


st.title("Journey Risk")
st.write("Enter a trip in Great Britain to see how many collisions are expected along the way at that date and time, "
         "compared with a normal weekday, and how severe a collision would likely be on each part of the route.")

# Starting values: a journey opened from "My saved items", otherwise the user's profile, otherwise an example.
user = auth.current_user()
st.session_state.setdefault("j_from", (user or {}).get("home_town") or "London")
st.session_state.setdefault("j_to", "Manchester")
st.session_state.setdefault("j_date", core.next_bank_holiday(date.today()))   # shows the holiday effect
st.session_state.setdefault("j_time", time(12, 0))
st.session_state.setdefault("j_vehicle", (user or {}).get("default_vehicle") or "Car")
st.session_state.setdefault("j_weather", "Fine")
st.session_state.setdefault("j_surface", "Dry")

with st.form("journey"):
    c1, c2 = st.columns(2)
    start = c1.text_input("From", key="j_from")
    end = c2.text_input("To", key="j_to")
    c1, c2, c3 = st.columns(3)
    day = c1.date_input("Date", key="j_date", format="DD/MM/YYYY")
    depart = c2.time_input("Departure time", key="j_time", step=900)
    vehicle = c3.selectbox("Your vehicle", list(MY_VEHICLE), key="j_vehicle")
    c1, c2 = st.columns(2)
    weather = c1.selectbox("Weather", list(OPT["weather_conditions"]), key="j_weather")
    surface = c2.selectbox("Road surface", list(OPT["road_surface_conditions"]), key="j_surface")
    submitted = st.form_submit_button("Check journey", type="primary")

if submitted:
    with st.spinner("Finding the places and the route…"):
        try:
            a, b = find_place(start), find_place(end)
        except Exception as e:                      # no internet, service busy, etc.
            st.error(f"The place search service didn't respond ({type(e).__name__}). Wait a minute and try again, "
                     "or use a major town or city name, which works without the place search.")
            st.stop()
        if not a or not b:
            st.error(f"Couldn't find “{start if not a else end}” in Great Britain. Try a town, city or postcode.")
            st.stop()
        if J.in_northern_ireland(*a[:2]) or J.in_northern_ireland(*b[:2]):
            st.error("Northern Ireland isn't covered: the data (STATS19) only includes Great Britain.")
            st.stop()
        try:
            route = find_route(a[:2], b[:2])
        except Exception as e:
            st.error(f"The road route service didn't respond ({type(e).__name__}), so no forecast can be made for this trip. "
                     "Predictions need the real roads, so the page shows nothing rather than guessing. "
                     "Try again in a few minutes. On some home internet connections the free route service is blocked; "
                     "the online version of this website requests routes from its own server instead.")
            st.stop()
    if not route:
        st.error("No driving route was found between those places.")
        st.stop()
    when = datetime.combine(day, depart)
    sections = J.forecast_sections(fb, J.split_sections(route, when))
    for s in sections:
        sc = J.section_scenario(s, OPT["weather_conditions"][weather], OPT["road_surface_conditions"][surface], MY_VEHICLE[vehicle])
        s["scenario"] = sc
        s["severity"] = core.predict(bundle, core.build_row(sc, presets, bundle))
    st.session_state["trip"] = {"a": a, "b": b, "route": route, "sections": sections, "when": when, "start": start,
                                "end": end, "weather": weather, "surface": surface, "vehicle": vehicle}

trip = st.session_state.get("trip")
if not trip:
    st.info("Enter a journey and press **Check journey**.")
    st.stop()

secs, route, when = trip["sections"], trip["route"], trip["when"]
known = [s for s in secs if s["expected"] is not None]
change = sum(s["expected"] for s in known) / max(sum(s["normal"] for s in known), 1e-9) - 1 if known else 0
d = when.date()
day_note = core.day_name(d)
counted = d in core.BANK_HOLIDAYS or (d.month, d.day) == (12, 25)     # what the forecast model knows about

# ---------- plain-language helpers ----------
TRAFFIC_WORDS = {"Lower than usual": ("Fewer crashes than usual", "green"), "Typical": ("Usual number of crashes", "orange"),
                 "Higher than usual": ("More crashes than usual", "red"), "No data": ("No data", "gray")}


def severity_words(x):
    if x < 0.8:
        return "Crashes here are usually less serious", "green"
    if x < 1.5:
        return "Average seriousness", "orange"
    return "Crashes here tend to be more serious", "red"


def plain_reason(f, v):
    """Turn one model input into everyday words, e.g. speed_limit 60 -> 'the 60 mph speed limit'."""
    v = float(v)
    if f == "speed_limit":
        return f"the {int(v)} mph speed limit"
    if f == "urban_or_rural_area":
        return "a rural road" if v == 2 else "a town or city road"
    if f in ("junction_detail", "junction_control", "second_road_class"):
        return "being away from junctions" if v in (0, -1) else "a junction"
    if f == "first_road_class":
        return {1: "a motorway", 3: "an A road", 4: "a B road"}.get(int(v), "a minor road")
    if f == "light_conditions":
        return "daylight" if v == 1 else "darkness"
    if f == "road_type":
        return "a dual carriageway" if v == 3 else "a single carriageway" if v == 6 else "the road layout"
    if f == "weather_conditions":
        return {1: "fine weather", 2: "rain", 3: "snow", 7: "fog"}.get(int(v), "the weather")
    if f == "road_surface_conditions":
        return {1: "a dry road", 2: "a wet road", 3: "snow on the road", 4: "ice on the road"}.get(int(v), "the road surface")
    if f == "hour":
        return f"the time of day ({int(v):02d}:00)"
    if f.startswith("veh_"):
        return labels["names"].get(f, f).replace(" involved", "").lower() + (" involved" if v else " not involved")
    if f in ("month", "day_of_week", "is_weekend", "is_bank_holiday", "is_christmas_day"):
        return "the date"
    return core.describe(f, v, labels).lower()


def reasons(section, n=3):
    """The inputs that raised (and lowered) this section's fatal risk most, in everyday words, without repeats."""
    X = core.build_row(section["scenario"], presets, bundle)
    contrib = core.shap_for(explainer, X, 2)
    up, down = [], []
    for f in contrib.sort_values(ascending=False).index:
        phrase = plain_reason(f, X.iloc[0][f])
        if contrib[f] > 0 and phrase not in up and len(up) < n:
            up.append(phrase)
    for f in contrib.sort_values().index:
        phrase = plain_reason(f, X.iloc[0][f])
        if contrib[f] < 0 and phrase not in down and phrase not in up and len(down) < 2:
            down.append(phrase)
    return up, down


def join_words(items):
    items = [f"**{i}**" for i in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# ---------- summary ----------
if change <= -0.05:
    traffic_value, traffic_text = f"{-change:.0%} quieter", f"about **{-change:.0%} fewer collisions** than on a normal weekday at these times"
elif change >= 0.05:
    traffic_value, traffic_text = f"{change:.0%} busier", f"about **{change:.0%} more collisions** than on a normal weekday at these times"
else:
    traffic_value, traffic_text = "About normal", "about the **same number of collisions** as a normal weekday at these times"

m = st.columns(4)
m[0].metric("Distance", f"{route['distance_km']:.0f} km")
m[1].metric("Driving time", f"{int(route['duration_h'])} h {int(route['duration_h'] % 1 * 60):02d} min")
m[2].metric("Crashes expected", traffic_value, help="Compared with a normal Tuesday at the same times of day. "
            "Based on 2021–2023 collision counts in the areas the route passes through.")
m[3].metric("Day", when.strftime("%A"))
if counted:
    st.info(f"**{day_note}.** The forecast takes bank holidays and Christmas Day into account, because fewer people "
            "drive to work on these days.", icon=":material/celebration:")
elif day_note != when.strftime("%A"):
    st.info(f"**{day_note}.** The forecast treats it as a normal {when:%A}.", icon=":material/event:")
st.markdown(f"Leaving **{when:%H:%M} on {when:%A %d %B %Y}**, the forecast is {traffic_text}.")
if user:
    if st.button("Save this journey", icon=":material/bookmark_add:"):
        worst = max(secs, key=lambda s: s["severity"]["fatal_x_avg"])
        db.save_journey(user["id"], {"from": trip["start"], "to": trip["end"], "date": str(when.date()),
                                     "time": f"{when:%H:%M}", "vehicle": trip["vehicle"], "weather": trip["weather"],
                                     "surface": trip["surface"], "forecast_change": change,
                                     "worst_fatal_x": worst["severity"]["fatal_x_avg"], "worst_road": worst["place"]})
        st.session_state["alerts_checked"] = False      # check for alerts again, now there's a new journey
        st.success("Saved. You'll find it under **My saved items**, and get an alert there if it looks busier or riskier than usual.")
else:
    st.caption("Log in to save this journey and get alerts before you travel.")

OPTION_COUNT, OPTION_SERIOUS = "How many crashes to expect", "How serious a crash would be"
colour_by = st.radio("Colour the route by", [OPTION_COUNT, OPTION_SERIOUS], horizontal=True,
                     help="How many crashes: the number of crashes expected where and when you'll be driving, compared with "
                          "a normal weekday. How serious: if a crash did happen there, how likely it is that someone is "
                          "badly hurt or killed, compared with an average crash.")
by_forecast = colour_by == OPTION_COUNT


def colour_key(items):
    """A row of coloured squares with labels, shown above the map."""
    html = " &nbsp;&nbsp; ".join(f'<span style="display:inline-block;width:14px;height:14px;background:{c};'
                                 f'border-radius:3px;vertical-align:-2px"></span> {t}' for c, t in items)
    st.markdown(html, unsafe_allow_html=True)


if by_forecast:
    colour_key([("#21894d", "Fewer crashes expected than on a normal weekday"), ("#d99a00", "About the usual number"),
                ("#c8102e", "More crashes expected than usual")])
else:
    colour_key([("#21894d", "If a crash happens, usually less serious"), ("#d99a00", "Average seriousness"),
                ("#c8102e", "If a crash happens, more likely to be serious")])

fmap = folium.Map(location=[(trip["a"][0] + trip["b"][0]) / 2, (trip["a"][1] + trip["b"][1]) / 2], zoom_start=7,
                  tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
                  attr="Tiles © Esri")
for s in secs:
    words = TRAFFIC_WORDS[s["level"]][0] if by_forecast else severity_words(s["severity"]["fatal_x_avg"])[0]
    colour = FORECAST_COLOURS[s["level"]] if by_forecast else severity_colour(s["severity"]["fatal_x_avg"])
    folium.PolyLine(s["points"], color=colour, weight=7, opacity=0.9,
                    tooltip=f"{s['place']}, around {s['time']:%H:%M}: {words}").add_to(fmap)
folium.Marker(trip["a"][:2], tooltip=f"Start: {trip['a'][2]}", icon=folium.Icon(color="green")).add_to(fmap)
folium.Marker(trip["b"][:2], tooltip=f"End: {trip['b'][2]}", icon=folium.Icon(color="red")).add_to(fmap)
fmap.fit_bounds([[min(p[0] for p in route["coords"]), min(p[1] for p in route["coords"])],
                 [max(p[0] for p in route["coords"]), max(p[1] for p in route["coords"])]])
st_folium(fmap, height=480, use_container_width=True, returned_objects=[], key="journey_map")
st.caption("Hover over the route to see each stretch.")

# ---------- your route, as a few stretches ----------
stretches = []
for s in secs:
    key = (s["place"], s["level"], severity_words(s["severity"]["fatal_x_avg"])[0])
    if stretches and stretches[-1]["key"] == key:
        stretches[-1]["end"] = s["time"]
    else:
        stretches.append({"key": key, "start": s["time"], "end": s["time"], "section": s})

left, right = st.columns([3, 2])
with left:
    st.subheader("Your route")
    with st.container(border=True):
        for part in stretches:
            road, level, _ = part["key"]
            t, tc = TRAFFIC_WORDS[level]
            sv, sc = severity_words(part["section"]["severity"]["fatal_x_avg"])
            times_ = f"{part['start']:%H:%M}" + (f"–{part['end']:%H:%M}" if part["end"] != part["start"] else "")
            st.markdown(f"**{times_} · {road}**  \n:{tc}-badge[{t}] :{sc}-badge[{sv}]")
with right:
    risky = max(secs, key=lambda s: s["severity"]["fatal_x_avg"])
    up, down = reasons(risky)
    st.subheader("Where to take most care")
    with st.container(border=True):
        x = risky["severity"]["fatal_x_avg"]
        st.markdown(f"**{risky['place']}, around {risky['time']:%H:%M}**")
        if x >= 1:
            st.markdown(f"If a crash happens here, it is **{charts.times(x)} as likely to be fatal** as an average crash "
                        f"({risky['severity']['proba'][2]:.1%} compared with {bundle['class_priors'][2]:.1%}).")
        else:
            st.markdown(f"Even the highest-risk part of this trip is below average: crashes here are fatal "
                        f"{risky['severity']['proba'][2]:.1%} of the time, against {bundle['class_priors'][2]:.1%} overall.")
        if up:
            st.markdown(f"Mainly because of {join_words(up)}.")
        if down:
            st.markdown(f"Lowering the risk: {join_words(down)}.")

# ---------- PDF report ----------
duration = f"{int(route['duration_h'])} h {int(route['duration_h'] % 1 * 60):02d} min"
summary = f"Leaving {when:%H:%M} on {when:%A %d %B %Y}, the forecast is {traffic_text.replace('**', '')}."
pdf_rows = []
for part in stretches:
    times_ = f"{part['start']:%H:%M}" + (f"-{part['end']:%H:%M}" if part["end"] != part["start"] else "")
    pdf_rows.append((times_, part["key"][0], TRAFFIC_WORDS[part["key"][1]][0], part["key"][2]))
pdf = report.journey_report(
    dict(start=trip["start"], end=trip["end"], leaving=f"{when:%A %d %B %Y}, {when:%H:%M}", day_type=day_note,
         vehicle=trip["vehicle"], weather=trip["weather"], surface=trip["surface"],
         distance=f"{route['distance_km']:.0f} km", duration=duration, summary=summary),
    pdf_rows,
    dict(place=risky["place"], time=f"{risky['time']:%H:%M}", fatal_pct=risky["severity"]["proba"][2],
         fatal_x=risky["severity"]["fatal_x_avg"], avg_pct=bundle["class_priors"][2], up=up, down=down),
    report.model_facts(bundle, metrics), report.forecast_facts(forecast_metrics), user["name"] if user else None)
st.session_state["pdf_journey"] = pdf                     # the Reports page offers it again
st.download_button("Download PDF report", pdf, file_name="journey_report.pdf", mime="application/pdf",
                   icon=":material/download:")

# ---------- details for anyone who wants the numbers ----------
with st.expander("Show details: every section and the full model explanation"):
    table = pd.DataFrame([{
        "Section": i, "Where": s["place"], "Road type": s["label"], "Reached at": f"{s['time']:%H:%M}",
        "Collision forecast": s["level"], "vs normal weekday": f"{s['ratio'] - 1:+.0%}" if s["ratio"] else "–",
        "Fatal if a crash happens": f"{s['severity']['proba'][2]:.2%} ({charts.times(s['severity']['fatal_x_avg'])} avg)",
    } for i, s in enumerate(secs, 1)])
    st.dataframe(table, hide_index=True, width="stretch")
    pick = st.selectbox("Explain one section", range(len(secs)), index=secs.index(risky),
                        format_func=lambda i: f"{i + 1}: {secs[i]['place']}, reached {secs[i]['time']:%H:%M}")
    s = secs[pick]
    X = core.build_row(s["scenario"], presets, bundle)
    c1, c2 = st.columns(2)
    with c1:
        charts.risk_metrics(s["severity"], bundle["class_priors"])
        charts.probability_bars(s["severity"]["proba"], bundle["labels"], key="journey_p")
    with c2:
        charts.shap_bars(core.shap_for(explainer, X, 2), X, labels, "Fatal", key="journey_s")

st.caption("How this works: the collision forecast compares the areas your route passes through with a normal weekday at the "
           "same times. Crash severity assumes typical speed limits for each road type (motorway 70 mph, A and B roads 60 mph, "
           f"local roads 30 mph) and a crash between your {trip['vehicle'].lower()} and a car. It describes patterns in past "
           "collisions (2021–2025), not whether you will crash. Places: OpenStreetMap. Route: OSRM. Map tiles © Esri.")
