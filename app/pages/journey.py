# ===== pages/journey.py: THE JOURNEY RISK PAGE =====
# Places (Nominatim/Photon) -> route (OSRM) -> sections -> forecast model (how many crashes) +
# severity model and SHAP (how serious) -> Folium map, summary, PDF report.
from datetime import date, datetime, time, timedelta

import folium
import joblib
import pandas as pd
import plotly.express as px
import shap
import streamlit as st
from streamlit_folium import st_folium

import auth
import charts
import core
import db
import journey as J
import report

# Colours for 'fewer / usual / more crashes than usual'
FORECAST_COLOURS = {"Lower than usual": "#21894d", "Typical": "#d99a00", "Higher than usual": "#c8102e", "No data": "#8a96a8"}


@st.cache_resource
# Load both saved models once (cached): severity model + SHAP explainer, and the forecast model
def load_models():
    bundle = core.load_bundle()
    fb = J.prepare_forecast_bundle(joblib.load(core.MODELS / "forecast_model.joblib"))
    return bundle, shap.TreeExplainer(bundle["model"]), fb


@st.cache_data
# Load the presets, labels and metrics files once (cached)
def load_files():
    presets = core.load_json("scenario_presets.json")
    return (presets, core.readable_labels(core.load_json("feature_labels.json", core.MODELS), presets),
            core.load_json("severity_metrics.json", core.MODELS), core.load_json("forecast_metrics.json", core.MODELS))


@st.cache_data(ttl=86400, show_spinner=False)
# Find a place and a route, cached so the same trip doesn't call the map services again
def find_place(name):
    return J.geocode(name)


@st.cache_data(ttl=86400, show_spinner=False)
def find_route(a, b):
    return J.get_route(a, b)


# Load everything at the start of the page
bundle, explainer, fb = load_models()
presets, labels, metrics, forecast_metrics = load_files()
OPT = presets["options"]
AUTO = "Automatic (forecast)"      # use the weather forecast for each part of the route instead of one choice
MY_VEHICLE = {"Car": "veh_car", "Motorcycle": "veh_motorcycle", "Van": "veh_van", "HGV": "veh_hgv", "Bus or coach": "veh_bus"}


# Colour for a stretch, based on how much more likely a crash there is to be fatal than average
def severity_colour(x):
    return "#21894d" if x < 0.8 else "#d99a00" if x < 1.5 else "#c8102e"


# ----- the form: from, to, date, time, vehicle, weather, road surface -----
st.title("Journey Risk")
st.write("Enter a trip in Great Britain to see how many collisions are expected along the way at that date and time, "
         "compared with a normal weekday, and how severe a collision would likely be on each part of the route.")

# Starting values: a journey opened from "My saved items", otherwise the user's profile, otherwise an example.
user = auth.current_user()
TYPE_OTHER = "Type another place or postcode…"
PLACES = sorted(n.title().replace("Upon", "upon") for n in J.TOWNS)


# Put a place name into the two boxes: the dropdown if it is one of the listed towns, otherwise the typing box
def set_place(which, name):
    match = next((p for p in PLACES if p.lower() == str(name).strip().lower()), None)
    st.session_state[f"j_{which}_pick"] = match or TYPE_OTHER
    st.session_state[f"j_{which}_typed"] = "" if match else str(name)


for which, default in (("from", (user or {}).get("home_town") or "London"), ("to", "Manchester")):
    if f"j_{which}" in st.session_state:                 # a journey opened from "My saved items"
        set_place(which, st.session_state.pop(f"j_{which}"))
    elif f"j_{which}_pick" not in st.session_state:
        set_place(which, default)
st.session_state.setdefault("j_date", date.today())                     # today, so the weather forecast is available
st.session_state.setdefault("j_time", time(12, 0))
st.session_state.setdefault("j_vehicle", (user or {}).get("default_vehicle") or "Car")
st.session_state.setdefault("j_weather", AUTO)
st.session_state.setdefault("j_surface", AUTO)

# From and To sit outside the form so the To list updates straight away: the place chosen in From is left out of To
c1, c2 = st.columns(2)
from_pick = c1.selectbox("From", PLACES + [TYPE_OTHER], key="j_from_pick")
start = c1.text_input("Starting place or postcode", key="j_from_typed", placeholder="e.g. Bodmin or PL31 2AB") \
    if from_pick == TYPE_OTHER else from_pick
to_places = [p for p in PLACES if p != from_pick] + [TYPE_OTHER]
if st.session_state.get("j_to_pick") not in to_places:     # the old destination is now the start: pick another
    st.session_state["j_to_pick"] = to_places[0]
to_pick = c2.selectbox("To", to_places, key="j_to_pick")
end = c2.text_input("Destination or postcode", key="j_to_typed", placeholder="e.g. Truro or TR1 2AB") \
    if to_pick == TYPE_OTHER else to_pick

with st.form("journey"):
    c1, c2, c3 = st.columns(3)
    day = c1.date_input("Date", key="j_date", format="DD/MM/YYYY")
    depart = c2.time_input("Departure time", key="j_time", step=900)
    vehicle = c3.selectbox("Your vehicle", list(MY_VEHICLE), key="j_vehicle")
    c1, c2 = st.columns(2)
    weather = c1.selectbox("Weather", [AUTO] + list(OPT["weather_conditions"]), key="j_weather",
                           help="Automatic uses the weather forecast for the time you reach each part of the route "
                                "(for trips up to 15 days ahead; for a recent past trip it uses the weather on that day). Or choose one weather for the whole trip.")
    surface = c2.selectbox("Road surface", [AUTO] + list(OPT["road_surface_conditions"]), key="j_surface",
                           help="Automatic works out wet, icy or snowy roads from the forecast rain, snow and temperature.")
    # Say up front which dates the automatic weather covers, so nobody is surprised by the 'no weather' message
    first_ok = date.today() - timedelta(days=J.WEATHER_DAYS_BACK)
    last_ok = date.today() + timedelta(days=J.FORECAST_DAYS_AHEAD)
    st.caption(f":material/info: **Automatic weather** works for trips from **{first_ok:%d %B %Y}** to **{last_ok:%d %B %Y}** "
               f"(weather forecasts only reach {J.FORECAST_DAYS_AHEAD} days ahead). For other dates, choose the weather and "
               "road surface yourself, otherwise fine weather and a dry road are assumed.")
    submitted = st.form_submit_button("Check journey", type="primary")

# WHEN 'Check journey' IS PRESSED: find places, get the route, split it, forecast each section,
# then rate each section with the severity model. Clear error messages if a service fails.
if submitted:
    start, end = (start or "").strip(), (end or "").strip()
    if not start or not end:
        st.error("Type the " + ("starting place" if not start else "destination") + ", or choose one from the list.")
        st.stop()
    if start.lower() == end.lower():
        st.error("The start and the destination are the same place. Choose a different destination.")
        st.stop()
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
    # Weather: the forecast for each section (if Automatic), otherwise the user's choice for the whole trip
    series, got = None, 0
    if AUTO in (weather, surface):
        with st.spinner("Getting the weather forecast along the route…"):
            series = J.fetch_route_weather(sections, date.today())
            got = J.apply_route_weather(sections, series) if series else 0
    for s in sections:
        s["weather"] = s.get("weather", "Fine") if weather == AUTO else weather
        s["surface"] = s.get("surface", "Dry") if surface == AUTO else surface
        sc = J.section_scenario(s, OPT["weather_conditions"][s["weather"]], OPT["road_surface_conditions"][s["surface"]],
                                MY_VEHICLE[vehicle])
        s["scenario"] = sc
        s["severity"] = core.predict(bundle, core.build_row(sc, presets, bundle))
    st.session_state["trip"] = {"a": a, "b": b, "route": route, "sections": sections, "when": when, "start": start,
                                "end": end, "weather": weather, "surface": surface, "vehicle": vehicle,
                                "weather_series": series if AUTO in (weather, surface) else None,
                                "weather_found": got, "auto": AUTO in (weather, surface)}

# Stop here until a journey has been checked
trip = st.session_state.get("trip")
if not trip:
    st.info("Enter a journey and press **Check journey**.")
    st.stop()

# Whole-trip forecast: expected collisions vs a normal weekday at the same times
secs, route, when = trip["sections"], trip["route"], trip["when"]
known = [s for s in secs if s["expected"] is not None]
change = sum(s["expected"] for s in known) / max(sum(s["normal"] for s in known), 1e-9) - 1 if known else 0
d = when.date()
day_note = core.day_name(d)
counted = d in core.BANK_HOLIDAYS or (d.month, d.day) == (12, 25)     # what the forecast model knows about

# ---------- plain-language helpers ----------
# Helpers that turn numbers and model inputs into everyday words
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
# SUMMARY: 'quieter / about normal / busier', distance, driving time, day, bank holiday note, save button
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

# Weather along the route: what the forecast said for each part, or why it couldn't be used
if trip.get("auto"):
    if trip.get("weather_found"):
        parts = {}
        for s in secs:
            parts.setdefault((s["weather"], s["surface"]), []).append(s)
        bits = [f"**{w.lower()}, {sf.lower()} road** ({len(v)} of {len(secs)} parts, e.g. {v[0]['place']})" for (w, sf), v in
                sorted(parts.items(), key=lambda kv: -len(kv[1]))]
        temps = [s["forecast_weather"]["temp_c"] for s in secs if "forecast_weather" in s]
        st.info(("**Weather along the route (forecast):** " if trip["when"].date() >= date.today() else "**Weather along the route on that day:** ") + "; ".join(bits)
                + ((f". Temperature about {min(temps):.0f} °C." if round(min(temps)) == round(max(temps))
                    else f". Temperatures {min(temps):.0f} to {max(temps):.0f} °C.") if temps else ".")
                + " Weather data by [Open-Meteo.com](https://open-meteo.com/).",     # credit required by its CC BY 4.0 licence
                icon=":material/partly_cloudy_day:")
    else:
        why = {"too far ahead": f"weather forecasts only go {J.FORECAST_DAYS_AHEAD} days ahead",
               "too long ago": f"weather is only kept for the last {J.WEATHER_DAYS_BACK} days",
               "ok": "the weather service didn't respond (check the internet connection and try again)"}[
            J.weather_date_status(trip["when"].date(), date.today())]
        st.warning(f"No weather could be found for this trip because {why}, so **fine weather and a dry road** were assumed. "
                   "You can choose the weather in the form instead.", icon=":material/cloud_off:")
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

# THE MAP: colour the route by number of crashes expected or by how serious a crash would be (Folium)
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
# Approved hazard reports within 2 km of the route, shown as orange warning markers
near_hazards = J.hazards_near_route(route, db.list_hazards(status="approved"))
for h in near_hazards:
    folium.Marker([h["lat"], h["lon"]], tooltip=f"Reported hazard: {h['category']} ({h['danger']} danger)",
                  icon=folium.Icon(color="orange", icon="exclamation-sign")).add_to(fmap)
st_folium(fmap, height=480, use_container_width=True, returned_objects=[], key="journey_map")
st.caption("Hover over the route to see each stretch." + (" Orange markers are hazards reported by users." if near_hazards else ""))
if near_hazards:
    with st.container(border=True):
        st.markdown(f"**{len(near_hazards)} reported hazard{'s' if len(near_hazards) > 1 else ''} near your route**")
        for h in near_hazards[:8]:
            st.markdown(f"- **{h['category']}** ({h['danger']} danger) in {h['town']}"
                        + (f", {h['location_detail']}" if h["location_detail"] else "") + f", about {h['km_from_route']} km from the route")

# ---------- your route, as a few stretches ----------
# 'Your route' list and 'Where to take most care' (the riskiest stretch and its reasons)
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
            wx = part["section"]
            st.markdown(f"**{times_} · {road}**  \n:{tc}-badge[{t}] :{sc}-badge[{sv}]"
                        + (f" :blue-badge[{wx['weather']}, {wx['surface'].lower()}]" if trip.get("auto") else ""))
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

# ---------- best time to leave ----------
# BEST TIME TO LEAVE: the same route checked for several departure times, to find when a crash would be least serious
st.subheader("Best time to leave")
st.write("Check the same route at other departure times. The main difference is usually **darkness**: on unlit roads "
         "a crash is far more likely to be fatal.")
default_hours = sorted({6, 9, 12, 15, 18, 21, when.hour})
hours = st.multiselect("Departure times to compare", list(range(24)), default=default_hours,
                       format_func=lambda h: f"{h:02d}:00", key="best_hours")
if len(hours) < 2:
    st.info("Pick at least two departure times to compare.")
else:
    with st.spinner("Checking each departure time…"):
        best_rows = J.compare_departures(fb, bundle, presets, route, when.date(), sorted(hours),
                                         OPT["weather_conditions"].get(trip["weather"], 1),
                                         OPT["road_surface_conditions"].get(trip["surface"], 1), MY_VEHICLE[trip["vehicle"]],
                                         weather_series=trip.get("weather_series"))
    safest = min(best_rows, key=lambda r: (r["fatal"], r["expected"] or 0))
    riskiest = max(best_rows, key=lambda r: r["fatal"])
    busiest = max((r["expected"] or 0) for r in best_rows) or 1
    with st.container(border=True):
        st.markdown(f"**Safest of these times: leave at {safest['depart']:%H:%M}** (arrive about {safest['arrive']:%H:%M}). "
                    f"If a crash happened, it would be fatal about **{safest['fatal']:.1%}** of the time "
                    f"({charts.times(safest['fatal_x'])} the average), against **{riskiest['fatal']:.1%}** "
                    f"({charts.times(riskiest['fatal_x'])}) if you leave at {riskiest['depart']:%H:%M}"
                    + (f", when {riskiest['dark_share']:.0%} of the drive would be in the dark." if riskiest["dark_share"] >= 0.25 else "."))
    table_rows = pd.DataFrame([{"Leave": f"{r['depart']:%H:%M}", "Arrive about": f"{r['arrive']:%H:%M}",
                                "Fatal if a crash happens": r["fatal"] * 100, "Killed or seriously injured": r["ksi"] * 100,
                                "Driving in the dark": r["dark_share"] * 100,
                                **({"Wet, icy or snowy roads": r["wet_share"] * 100} if r.get("wet_share") is not None else {}),
                                "Road busyness": 100 * (r["expected"] or 0) / busiest,
                                "Choice": "Safest" if r is safest else "Riskiest" if r is riskiest else "Other"} for r in best_rows])
    fig = px.bar(table_rows, x="Leave", y="Fatal if a crash happens", color="Choice",
                 text=table_rows["Fatal if a crash happens"].map("{:.1f}%".format),
                 hover_data={"Driving in the dark": ":.0f", "Road busyness": ":.0f", "Choice": False},
                 color_discrete_map={"Safest": "#21894d", "Riskiest": "#c8102e", "Other": "#8a96a8"})
    fig.update_layout(height=320, margin=dict(t=10, b=10), yaxis=dict(ticksuffix="%", title="Fatal if a crash happens"),
                      legend=dict(orientation="h", y=1.1, title=None))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(table_rows.drop(columns="Choice"), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.1f%%") for c in
                                ["Fatal if a crash happens", "Killed or seriously injured", "Driving in the dark",
                                 "Wet, icy or snowy roads"] if c in table_rows}
                 | {"Road busyness": st.column_config.ProgressColumn(format="%.0f", min_value=0, max_value=100,
                                                                     help="Collisions usually expected in the areas you pass "
                                                                          "(all traffic), as a share of the busiest time compared. "
                                                                          "Busier roads mostly mean more people travelling.")})
    st.caption(("Each time uses the weather forecast for the hours you would be driving. " if trip.get("weather_series") else
                "Same weather and road surface for every time. ") + "Same route and vehicle; only the departure time changes. "
               "Darkness uses typical sunrise and sunset times for the month.")

# ---------- PDF report ----------
# PDF report of the journey (ReportLab, in report.py)
duration = f"{int(route['duration_h'])} h {int(route['duration_h'] % 1 * 60):02d} min"
summary = f"Leaving {when:%H:%M} on {when:%A %d %B %Y}, the forecast is {traffic_text.replace('**', '')}."
pdf_rows = []
for part in stretches:
    times_ = f"{part['start']:%H:%M}" + (f"-{part['end']:%H:%M}" if part["end"] != part["start"] else "")
    pdf_rows.append((times_, part["key"][0], TRAFFIC_WORDS[part["key"][1]][0], part["key"][2]))
pdf = report.journey_report(
    dict(start=trip["start"], end=trip["end"], leaving=f"{when:%A %d %B %Y}, {when:%H:%M}", day_type=day_note,
         vehicle=trip["vehicle"], weather="Forecast along the route (weather data by Open-Meteo.com)" if trip["weather"] == AUTO else trip["weather"],
         surface="from the forecast" if trip["surface"] == AUTO else trip["surface"],
         distance=f"{route['distance_km']:.0f} km", duration=duration, summary=summary),
    pdf_rows,
    dict(place=risky["place"], time=f"{risky['time']:%H:%M}", fatal_pct=risky["severity"]["proba"][2],
         fatal_x=risky["severity"]["fatal_x_avg"], avg_pct=bundle["class_priors"][2], up=up, down=down),
    report.model_facts(bundle, metrics), report.forecast_facts(forecast_metrics), user["name"] if user else None)
st.session_state["pdf_journey"] = pdf                     # the Reports page offers it again
st.download_button("Download PDF report", pdf, file_name="journey_report.pdf", mime="application/pdf",
                   icon=":material/download:")

# ---------- details for anyone who wants the numbers ----------
# Details: table of every section and the SHAP explanation for one chosen section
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

# How it works, data sources and limitations
st.caption("How this works: the collision forecast compares the areas your route passes through with a normal weekday at the "
           "same times. Crash severity assumes typical speed limits for each road type (motorway 70 mph, A and B roads 60 mph, "
           f"local roads 30 mph) and a crash between your {trip['vehicle'].lower()} and a car. It describes patterns in past "
           "collisions (2021–2025), not whether you will crash. Places: OpenStreetMap. Route: OSRM. Map tiles © Esri.")
