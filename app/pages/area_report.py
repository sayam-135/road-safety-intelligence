# ===== pages/area_report.py: THE AREA REPORT PAGE =====
# A safety profile for one town or city, compared with the whole of Great Britain, with a downloadable PDF.
# Uses the same collision counts per ~3 km square as the Accident Map (notebook 06), so no model is needed.
import math

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import auth
import core
import journey as J
import report

SEVERITY = ["Slight", "Serious", "Fatal"]
SEV_COLOURS = {"Slight": "#d99a00", "Serious": "#d9621a", "Fatal": "#c8102e"}
TILES = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}"
DIRECTIONS = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]


@st.cache_data
# Load the counts per ~3 km square once (cached) and work out each square's centre
def load_cells():
    m = core.load_json("map_cells.json")
    cells = pd.DataFrame(m["rows"], columns=m["columns"])
    cells["lat"] = (cells["i"] + 0.5) * m["cell_lat"]
    cells["lon"] = (cells["j"] + 0.5) * m["cell_lon"]
    return cells, m["weather"], m["road"], m["light"]


# Distance in km from one point to many points at once (haversine formula, like journey.km_between)
def km_from(lat, lon, lats, lons):
    p1, p2 = np.radians(lat), np.radians(lats)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lons - lon) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


# Name a square by its distance and direction from the town centre, e.g. 'Central Leeds' or '6 km north-east'
def spot_name(lat, lon, town, tlat, tlon):
    km = float(km_from(tlat, tlon, np.array([lat]), np.array([lon]))[0])
    if km < 2.5:
        return f"Central {town}"
    angle = math.degrees(math.atan2((lon - tlon) * math.cos(math.radians(tlat)), lat - tlat)) % 360
    return f"{km:.0f} km {DIRECTIONS[int((angle + 22.5) // 45) % 8]} of {town}"


# Severity counts [slight, serious, fatal] for each value of one column
def by(frame, column, names):
    g = frame.groupby([column, "severity"])["n"].sum().unstack(fill_value=0).reindex(columns=[0, 1, 2], fill_value=0)
    return {names[int(k)]: g.loc[k].tolist() for k in g.index}


def ksi(counts):
    return (counts[1] + counts[2]) / max(sum(counts), 1)


cells, WEATHER, ROAD, LIGHT = load_cells()
user = auth.current_user()
towns = sorted({name.title().replace("Upon", "upon"): coords for name, coords in J.TOWNS.items()}.items())

st.title("Area Report")
st.write("A road safety profile for one town or city: how many collisions, how serious they were, under which conditions, "
         "and where, compared with Great Britain as a whole. Useful for councils, campaigners and residents.")

# ---------- choose the area ----------
c1, c2, c3 = st.columns([2, 1, 2])
names = [t for t, _ in towns]
default = (user or {}).get("home_town") or "Leeds"
default = default.title() if default.title() in names else "Leeds"
town = c1.selectbox("Town or city", names, index=names.index(default))
radius = c2.slider("Radius (km)", 3, 25, 10)
years = c3.multiselect("Years", [2021, 2022, 2023, 2024, 2025], default=[2021, 2022, 2023, 2024, 2025])
tlat, tlon = dict(towns)[town]
if not years:
    st.info("Pick at least one year.")
    st.stop()

gb = cells[cells["year"].isin(years)]
area = gb[km_from(tlat, tlon, gb["lat"].to_numpy(), gb["lon"].to_numpy()) <= radius]
if area.empty:
    st.info("No collisions recorded in this area for the years chosen. Try a larger radius.")
    st.stop()

sev_area = area.groupby("severity")["n"].sum().reindex([0, 1, 2], fill_value=0).tolist()
sev_gb = gb.groupby("severity")["n"].sum().reindex([0, 1, 2], fill_value=0).tolist()
total = sum(sev_area)

# ---------- headline numbers ----------
m = st.columns(4)
m[0].metric("Collisions", f"{total:,}", f"about {total / len(years):,.0f} a year", delta_color="off")
m[1].metric("Killed or seriously injured", f"{ksi(sev_area):.1%}", f"{(ksi(sev_area) - ksi(sev_gb)) * 100:+.1f} points vs GB",
            delta_color="inverse")
m[2].metric("Fatal collisions", f"{sev_area[2]:,}")
m[3].metric("Share of all GB collisions", f"{total / sum(sev_gb):.1%}")

# ---------- findings written from the numbers ----------
light = by(area, "light", LIGHT)
road = by(area, "road", ROAD)
yr = area.groupby(["year", "severity"])["n"].sum().unstack(fill_value=0).reindex(columns=[0, 1, 2], fill_value=0)
findings = [f"Within {radius} km of {town}, **{ksi(sev_area):.1%}** of collisions killed or seriously injured someone, "
            f"{'above' if ksi(sev_area) > ksi(sev_gb) else 'below'} the Great Britain figure of {ksi(sev_gb):.1%}."]
if "Dark" in light and "Daylight" in light and sum(light["Dark"]) >= 50:
    findings.append(f"After dark, **{ksi(light['Dark']):.1%}** of collisions killed or seriously injured someone, "
                    f"against {ksi(light['Daylight']):.1%} in daylight.")
big_roads = {k: v for k, v in road.items() if sum(v) >= 50}
if len(big_roads) >= 2:
    worst_road = max(big_roads, key=lambda k: ksi(big_roads[k]))
    road_words = {"Motorway": "motorways", "A road": "A roads", "B or C road": "B and C roads", "Unclassified": "unclassified roads"}
    findings.append(f"Collisions on **{road_words.get(worst_road, worst_road)}** were the most serious here: "
                    f"{ksi(big_roads[worst_road]):.1%} killed or seriously injured someone.")
if len(yr) >= 2:
    first, last = yr.index.min(), yr.index.max()
    a, b = yr.loc[first].sum(), yr.loc[last].sum()
    if a:
        change = b / a - 1
        findings.append(f"Collisions went from {a:,} in {first} to {b:,} in {last} "
                        + (f"(**{change:+.0%}**)." if abs(change) >= 0.01 else "(**about the same**)."))
if total < 100:
    findings.append("Small numbers: with fewer than 100 collisions, these percentages can change a lot from year to year.")
with st.container(border=True):
    for f in findings:
        st.markdown(f"- {f}")

# ---------- trend by year ----------
left, right = st.columns(2)
with left:
    st.subheader("Collisions per year")
    trend = pd.DataFrame([{"Year": str(y), "Severity": SEVERITY[s], "Collisions": int(yr.loc[y, s])}
                          for y in yr.index for s in range(3)])
    fig = px.bar(trend, x="Year", y="Collisions", color="Severity", color_discrete_map=SEV_COLOURS,
                 category_orders={"Severity": SEVERITY})
    fig.update_layout(height=340, margin=dict(t=10, b=10), legend=dict(orientation="h", y=1.1, title=None))
    st.plotly_chart(fig, width="stretch")

# ---------- conditions compared with Great Britain ----------
with right:
    st.subheader("How serious, compared with GB")
    groups = {"Lighting": ("light", LIGHT), "Road": ("road", ROAD), "Weather": ("weather", WEATHER)}
    pick = st.radio("Compare by", list(groups), horizontal=True, key="area_compare")
    col, labels = groups[pick]
    here, there = by(area, col, labels), by(gb, col, labels)
    comp = pd.DataFrame([{"Condition": k, "Where": w, "KSI %": 100 * ksi(d[k]), "Collisions": sum(d[k])}
                         for k in labels if k in here and k != "Other or unknown" and sum(here[k]) >= 30
                         for w, d in ((town, here), ("Great Britain", there))])
    if comp.empty:
        st.info("Too few collisions in this area to compare.")
    else:
        fig = px.bar(comp, x="KSI %", y="Condition", color="Where", barmode="group", orientation="h",
                     text=comp["KSI %"].map("{:.1f}%".format), hover_data={"Collisions": ":,"},
                     color_discrete_map={town: "#1d4f9c", "Great Britain": "#9fb3cf"})
        fig.update_layout(height=340, margin=dict(t=10, b=10), xaxis=dict(ticksuffix="%", title="Killed or seriously injured"),
                          yaxis=dict(title=None, autorange="reversed"), legend=dict(orientation="h", y=1.1, title=None))
        st.plotly_chart(fig, width="stretch")

# ---------- where in the area ----------
st.subheader("Where in the area")
sq = (area.groupby(["lat", "lon", "severity"])["n"].sum().unstack(fill_value=0)
      .reindex(columns=[0, 1, 2], fill_value=0).reset_index())
sq["all"] = sq[[0, 1, 2]].sum(axis=1)
sq["ksi"] = sq[1] + sq[2]
fig = go.Figure(go.Scattermap(
    lat=sq["lat"], lon=sq["lon"], mode="markers", hoverinfo="text",
    text=[f"<b>{int(a):,} collisions</b><br>{int(k):,} killed or seriously injured" for a, k in zip(sq["all"], sq["ksi"])],
    marker=dict(size=(6 + 22 * np.sqrt(sq["all"] / sq["all"].max())).tolist(), color=(sq["ksi"] / sq["all"]).tolist(),
                colorscale=[[0, "#f6d58e"], [0.5, "#d9621a"], [1, "#8c0a1f"]], cmin=0, cmax=0.5, opacity=0.75,
                colorbar=dict(title="KSI share", tickformat=".0%"))))
fig.update_layout(height=460, margin=dict(t=0, b=0, l=0, r=0),
                  map=dict(style="white-bg", center=dict(lat=tlat, lon=tlon), zoom=10 if radius <= 10 else 9,
                           layers=[{"below": "traces", "sourcetype": "raster", "source": [TILES],
                                    "sourceattribution": "Tiles © Esri"}]))
st.plotly_chart(fig, width="stretch")
st.caption("Each dot is a square about 3 km across: bigger means more collisions, darker means a larger share killed or "
           "seriously injured. Busy areas have more collisions mainly because more people travel there.")

top = sq.sort_values("all", ascending=False).head(10)
spots = [(spot_name(a, o, town, tlat, tlon), int(n), int(k), k / n) for a, o, n, k in zip(top["lat"], top["lon"], top["all"], top["ksi"])]
st.markdown("**Busiest spots**")
st.dataframe(pd.DataFrame([{"Rank": i, "Where": w, "Collisions": n, "Killed or seriously injured": k,
                            "Share serious or fatal": f"{s:.0%}"} for i, (w, n, k, s) in enumerate(spots, 1)]),
             hide_index=True, width="stretch")

# ---------- PDF ----------
pdf = report.area_report(
    dict(town=town, radius=radius, years=f"{min(years)}-{max(years)}" if len(years) > 1 else str(years[0]), total=total,
         per_year=total / len(years), ksi=ksi(sev_area), ksi_gb=ksi(sev_gb), fatal=sev_area[2]),
    findings, [(str(y), *map(int, yr.loc[y].tolist())) for y in yr.index],
    [(k, ksi(v), ksi(by(gb, "light", LIGHT)[k])) for k, v in light.items() if sum(v) >= 30]
    + [(k, ksi(v), ksi(by(gb, "road", ROAD)[k])) for k, v in road.items() if sum(v) >= 30],
    spots, user["name"] if user else None)
st.download_button("Download area report (PDF)", pdf, file_name=f"area_report_{town.lower().replace(' ', '_')}.pdf",
                   mime="application/pdf", icon=":material/download:")
st.caption("Police-reported injury collisions (DfT STATS19), counted in squares about 3 km across whose centre lies within the "
           "chosen distance of the town centre. Collisions that were not reported to the police are not included.")
