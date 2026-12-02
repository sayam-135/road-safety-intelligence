import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import core


@st.cache_data
def load():
    e = core.load_json("explorer.json")
    dims = e["dims"]
    shape = [len(v) for v in dims.values()]
    hour = np.array(e["hour"]).reshape(*shape, 24)       # severity × weather × lighting × road class × area × hour
    weekday = np.array(e["weekday"]).reshape(*shape, 7)
    return dims, hour, weekday, core.load_json("dashboard.json")["total"]


dims, hour_cube, wd_cube, total_all = load()

st.title("Accident Explorer")
st.write("Filter the historical collisions. Every chart updates.")

SEV_OPTIONS = {"All": [0, 1, 2], "Slight": [0], "Serious": [1], "Fatal": [2], "Killed or seriously injured": [1, 2]}
c = st.columns(5)
sev = c[0].selectbox("Severity", list(SEV_OPTIONS))
wx = c[1].selectbox("Weather", ["All"] + dims["wx"])
lt = c[2].selectbox("Lighting", ["All"] + dims["lt"])
rc = c[3].selectbox("Road class", ["All"] + dims["rc"])
ar = c[4].selectbox("Area", ["All"] + dims["ar"])


def pick(choice, values):
    return list(range(len(values))) if choice == "All" else [values.index(choice)]


def filtered(cube, severities):
    sub = cube[np.ix_(severities, pick(wx, dims["wx"]), pick(lt, dims["lt"]), pick(rc, dims["rc"]), pick(ar, dims["ar"]),
                      range(cube.shape[-1]))]
    return sub.sum(axis=(0, 1, 2, 3, 4))


by_hour = filtered(hour_cube, SEV_OPTIONS[sev])
by_wd = filtered(wd_cube, SEV_OPTIONS[sev])
n = int(by_hour.sum())
all_sev = filtered(hour_cube, [0, 1, 2]).sum()
ksi = filtered(hour_cube, [1, 2]).sum()

k = st.columns(4)
k[0].metric("Matching collisions", f"{n:,}")
k[1].metric("Killed or seriously injured", f"{ksi / all_sev:.1%}" if all_sev else "–",
            help="Share of collisions matching the weather, lighting, road and area filters that killed or seriously injured someone.")
k[2].metric("Busiest hour", f"{int(by_hour.argmax()):02d}:00" if n else "–")
k[3].metric("Share of all collisions", f"{n / total_all:.1%}")

left, right = st.columns(2)
with left:
    st.subheader("By hour of day")
    fig = px.bar(pd.DataFrame({"Hour": [f"{h:02d}" for h in range(24)], "Collisions": by_hour}), x="Hour", y="Collisions",
                 color_discrete_sequence=["#1d4f9c"])
    fig.update_layout(height=340, margin=dict(t=10, b=10))
    st.plotly_chart(fig, width="stretch")
with right:
    st.subheader("By day of week")
    names = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
    order = [1, 2, 3, 4, 5, 6, 0]                          # show Monday first
    fig = px.bar(pd.DataFrame({"Day": [names[i] for i in order], "Collisions": by_wd[order]}), x="Collisions", y="Day",
                 orientation="h", color_discrete_sequence=["#1d4f9c"])
    fig.update_layout(height=340, margin=dict(t=10, b=10), yaxis=dict(autorange="reversed", title=None))
    st.plotly_chart(fig, width="stretch")

if n == 0:
    st.info("No collisions match these filters. Try widening them.")
st.caption("Based on 2021–2025 STATS19 collisions with complete weather, lighting, road class and area records.")
