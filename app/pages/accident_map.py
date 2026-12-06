# ===== pages/accident_map.py: THE ACCIDENT MAP PAGE =====
# Reads collision counts per ~3 km square for every filter combination (notebook 06) and draws a Plotly map.
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import core
import journey as J

SEVERITY = ["Slight", "Serious", "Fatal"]
TILES = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}"


@st.cache_data
# Load the map data once (cached): map_cells.json and fatal_points.json
def load_map_data():
    """Collision counts per ~3 km square for every filter combination (made by notebook 06)."""
    m = core.load_json("map_cells.json")
    cells = pd.DataFrame(m["rows"], columns=m["columns"])
    cells["lat"] = ((cells["i"] + 0.5) * m["cell_lat"]).round(4)      # centre of each square
    cells["lon"] = ((cells["j"] + 0.5) * m["cell_lon"]).round(4)
    f = core.load_json("fatal_points.json")
    return cells, pd.DataFrame(f["rows"], columns=f["columns"]), m["weather"], m["road"], m["light"]


# London is too big for one name, so a few well-known districts are added to the built-in towns.
# London districts, so places in London get sensible names
LONDON = J.LONDON_DISTRICTS
PLACES = {**J.TOWNS, **LONDON}


# Name a spot by the nearest town or London district, e.g. '6 km north-east of Leeds'
def place_name(lat, lon):
    """Describe a spot by the nearest town or London district, e.g. 'Central Leeds' or '6 km north-east of Leeds'."""
    name, (tlat, tlon) = min(PLACES.items(), key=lambda kv: J.km_between((lat, lon), kv[1]))
    town = name.title().replace("Upon", "upon").replace("Of", "of")
    km = J.km_between((lat, lon), (tlat, tlon))
    if km < 2.5:
        return town if name in LONDON else f"Central {town}"
    angle = math.degrees(math.atan2(lon - tlon, lat - tlat)) % 360      # 0 = north, 90 = east
    direction = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"][round(angle / 45) % 8]
    return f"{km:.0f} km {direction} of {town}"


cells, fatal, WEATHER, ROAD, LIGHT = load_map_data()

# ----- the page: title and filters (years, severity, weather, road, lighting, what to show) -----
st.title("Accident Map")
st.write("See where collisions happened in Great Britain from 2021 to 2025. Choose what to show, then zoom in on the "
         "worst areas. Each dot is an area about 3 km across.")

# ---------- filters ----------
COUNT, SHARE = "Number of collisions", "Share killed or seriously injured"
with st.container(border=True):
    colour_by = st.radio("Show", [COUNT, SHARE], horizontal=True,
                         help="Number: where most collisions happen, which mostly shows where traffic is busy. Share: of "
                              "the collisions in an area, how many were serious or fatal. Only areas with 20 or more "
                              "collisions are shown, so one bad crash doesn't make a quiet village look dangerous.")
    by_share = colour_by == SHARE
    c1, c2 = st.columns(2)
    years = c1.select_slider("Years", options=[2021, 2022, 2023, 2024, 2025], value=(2021, 2025))
    severities = c2.pills("Severity", SEVERITY, default=SEVERITY, selection_mode="multi", disabled=by_share,
                          help="Slight: minor injuries. Serious: for example broken bones or a hospital stay. "
                               "Fatal: someone died within 30 days. Not used when showing the share, which always "
                               "compares serious and fatal collisions with all collisions.")
    c1, c2, c3 = st.columns(3)
    weather = c1.selectbox("Weather", ["All"] + WEATHER)
    road = c2.selectbox("Road class", ["All"] + ROAD, help="Motorway: M roads. A road: main roads. B or C road: "
                                                            "smaller roads. Unclassified: minor local streets.")
    light = c3.selectbox("Lighting", ["All"] + LIGHT)

if by_share:
    severities = SEVERITY
if not severities:
    st.warning("Pick at least one severity.")
    st.stop()


# Keep only the rows that match the filters
def matches(frame):
    """True for rows that fit the filters. Filters are stored as positions in the lists, e.g. Rain = 1."""
    keep = frame["year"].between(*years)
    if weather != "All":
        keep &= frame["weather"] == WEATHER.index(weather)
    if road != "All":
        keep &= frame["road"] == ROAD.index(road)
    if light != "All":
        keep &= frame["light"] == LIGHT.index(light)
    return keep


# One row per square: collisions of the chosen severities (n), all collisions, and killed or seriously injured.
# Add up the matching counts for each square, and work out the share killed or seriously injured
rows = cells[matches(cells)]
picked = rows["severity"].isin([SEVERITY.index(s) for s in severities])
area = pd.DataFrame({"n": rows[picked].groupby(["lat", "lon"])["n"].sum(),
                     "all": rows.groupby(["lat", "lon"])["n"].sum(),
                     "ksi": rows[rows["severity"] > 0].groupby(["lat", "lon"])["n"].sum(),
                     "fatal": rows[rows["severity"] == 2].groupby(["lat", "lon"])["n"].sum()}).fillna(0).reset_index()
area["ksi_share"] = area["ksi"] / area["all"]
shown = area[area["all"] >= 20] if by_share else area[area["n"] > 0]

if shown.empty:
    st.info("No collisions match these filters.")
    st.stop()

# ---------- headline numbers ----------
# Number boxes: collisions, fatal, share killed or seriously injured, areas shown
m = st.columns(4)
m[0].metric("Collisions", f"{int(area['n'].sum()):,}")
m[1].metric("Fatal", f"{int(area['fatal'].sum()) if 'Fatal' in severities else 0:,}")
m[2].metric("Killed or seriously injured", f"{area['ksi'].sum() / area['all'].sum():.1%}",
            help="Share of all collisions matching the year, weather, road and lighting filters where someone was "
                 "killed or seriously injured.")
m[3].metric("Areas shown", f"{len(shown):,}")

# ---------- worst areas ----------
# The 10 worst areas, named after the nearest town; zoom list and 'show each fatal collision' switch
worst = shown.sort_values("ksi_share" if by_share else "n", ascending=False).head(10)
worst = worst.assign(place=[place_name(a, b) for a, b in zip(worst["lat"], worst["lon"])])

c1, c2 = st.columns([2, 1])
zoom_to = c1.selectbox("Zoom to", ["All of Great Britain"] + [f"{k}. {p}" for k, p in enumerate(worst["place"], 1)],
                       help="The worst areas for the filters you chose, listed in the table under the map.")
show_fatal = c2.toggle("Show each fatal collision", value=False)
if zoom_to == "All of Great Britain":
    centre, zoom = dict(lat=54.6, lon=-3.2), 4.7
else:
    row = worst.iloc[int(zoom_to.split(".")[0]) - 1]
    centre, zoom = dict(lat=float(row["lat"]), lon=float(row["lon"])), 11

# ---------- map ----------
if not by_share:
    colour, scale = np.log10(shown["n"]), "YlOrRd"            # log scale, otherwise London hides everything else
    bar = dict(title="Collisions", tickvals=[0, 1, 2, 3], ticktext=["1", "10", "100", "1,000"])
else:
    colour, scale = shown["ksi_share"] * 100, "RdYlGn_r"
    bar = dict(title="% killed or<br>seriously injured", ticksuffix="%")
# Draw the map: one dot per square (bigger and darker = more collisions or higher share)
hover = [f"<b>{int(n):,} collisions</b><br>{int(k):,} of all {int(a):,} killed or seriously injured ({s:.0%})"
         for n, a, k, s in zip(shown["n"], shown["all"], shown["ksi"], shown["ksi_share"])]

fig = go.Figure(go.Scattermap(lat=shown["lat"], lon=shown["lon"], mode="markers", text=hover, hoverinfo="text",
                              marker=dict(size=7 if zoom < 8 else 16, color=colour, colorscale=scale, opacity=0.75,
                                          colorbar=bar), name="Areas"))
if show_fatal:
    f = fatal[matches(fatal)]
    text = [f"<b>Fatal collision</b><br>{d}, {h:02d}:00<br>{ROAD[r]}, {s} mph limit<br>{WEATHER[w]}, {LIGHT[l].lower()}<br>"
            f"{v} vehicle(s), {c} casualty(ies)" if h >= 0 else f"<b>Fatal collision</b><br>{d}"
            for d, h, r, s, w, l, v, c in zip(f["date"], f["hour"], f["road"], f["speed"], f["weather"], f["light"],
                                              f["vehicles"], f["casualties"])]
    fig.add_trace(go.Scattermap(lat=f["lat"], lon=f["lon"], mode="markers", text=text, hoverinfo="text",
                                marker=dict(size=5 if zoom < 8 else 10, color="#111111"), name="Fatal collisions"))
    st.caption(f"Black dots: {len(f):,} fatal collisions matching the year, weather, road and lighting filters.")
fig.update_layout(height=640, margin=dict(t=0, b=0, l=0, r=0), showlegend=False,
                  map=dict(style="white-bg", center=centre, zoom=zoom,
                           layers=[{"below": "traces", "sourcetype": "raster", "sourceattribution": "Tiles © Esri",
                                    "source": [TILES]}]))
st.plotly_chart(fig, width="stretch", key=f"map_{zoom_to}")

# The 'Worst areas' table
st.subheader("Worst areas for these filters")
table = worst.assign(**{"Collisions": worst["all" if by_share else "n"].astype(int), "Killed or seriously injured": worst["ksi"].astype(int),
                        "Share serious or fatal": (worst["ksi_share"] * 100).round(1)})
table.insert(0, "Rank", range(1, len(table) + 1))
st.dataframe(table[["Rank", "place", "Collisions", "Killed or seriously injured", "Share serious or fatal"]]
             .rename(columns={"place": "Area"}), hide_index=True, width="stretch",
             column_config={"Share serious or fatal": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100)})
st.caption("Areas are named after the nearest large town. Busy areas have more collisions mainly because more people "
           "travel there, so a high number doesn't mean a road is more dangerous per journey. Use **Share killed or "
           "seriously injured** to see where crashes tend to be worse. Source: DfT STATS19, police-reported collisions.")
