# ===== pages/explorer.py: THE ACCIDENT EXPLORER PAGE =====
# Reads counts by severity, weather, lighting, road class, area and hour/weekday (notebook 04) and adds them up.
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import core

SEV_OPTIONS = {"All": [0, 1, 2], "Slight": [0], "Serious": [1], "Fatal": [2], "Killed or seriously injured": [1, 2]}
DIM_NAMES = {"wx": "Weather", "lt": "Lighting", "rc": "Road class", "ar": "Area"}
KSI_COLOUR, FATAL_COLOUR, COUNT_COLOUR = "#d9621a", "#c8102e", "#1d4f9c"
MIN_COUNT = 300      # fewest collisions before a percentage is shown, so tiny groups can't give misleading jumps
DAY_NAMES = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
DAY_ORDER = [1, 2, 3, 4, 5, 6, 0]                          # show Monday first


@st.cache_data
# Load explorer.json once (cached) and reshape it into two 'cubes' of counts
def load():
    e = core.load_json("explorer.json")
    dims = e["dims"]
    shape = [len(v) for v in dims.values()]
    hour = np.array(e["hour"]).reshape(*shape, 24)       # severity × weather × lighting × road class × area × hour
    weekday = np.array(e["weekday"]).reshape(*shape, 7)
    return dims, hour, weekday, core.load_json("dashboard.json")["total"]


dims, hour_cube, wd_cube, total_all = load()

# ----- the filters -----
st.title("Accident Explorer")
st.write("Filter the historical collisions to see **when** they happen and **when they are most serious**. "
         "Every chart and sentence updates with the filters.")

c = st.columns(5)
sev = c[0].selectbox("Severity", list(SEV_OPTIONS))
choice = {"wx": c[1].selectbox("Weather", ["All"] + dims["wx"]),
          "lt": c[2].selectbox("Lighting", ["All"] + dims["lt"]),
          "rc": c[3].selectbox("Road class", ["All"] + dims["rc"]),
          "ar": c[4].selectbox("Area", ["All"] + dims["ar"])}


# Positions of the chosen values (or all values when 'All' is picked)
def pick(key, keep_all=False):
    values = dims[key]
    return list(range(len(values))) if keep_all or choice[key] == "All" else [values.index(choice[key])]


# Add up the counts that match the filters, for each severity and each hour (or weekday)
def by_severity(cube):
    """Counts per severity (rows) and per hour or weekday (columns) for the weather, lighting, road and area filters."""
    sub = cube[np.ix_(range(3), pick("wx"), pick("lt"), pick("rc"), pick("ar"), range(cube.shape[-1]))]
    return sub.sum(axis=(1, 2, 3, 4))


# Fatal % and killed-or-seriously-injured % for each hour/day (hidden below 300 collisions)
def shares(counts):
    """Fatal and killed-or-seriously-injured shares (in %) for each column; hidden where there are too few collisions."""
    total = counts.sum(axis=0)
    ok = total >= MIN_COUNT
    with np.errstate(divide="ignore", invalid="ignore"):
        fatal = np.where(ok, 100 * counts[2] / total, np.nan)
        ksi = np.where(ok, 100 * (counts[1] + counts[2]) / total, np.nan)
    return fatal, ksi, total


# Do the sums for the chosen filters
hour_sev, wd_sev = by_severity(hour_cube), by_severity(wd_cube)
by_hour, by_wd = hour_sev[SEV_OPTIONS[sev]].sum(axis=0), wd_sev[SEV_OPTIONS[sev]].sum(axis=0)
n = int(by_hour.sum())
all_sev = hour_sev.sum()
fatal_h, ksi_h, total_h = shares(hour_sev)
fatal_d, ksi_d, total_d = shares(wd_sev)

# Number boxes: matching collisions, KSI share, busiest hour, most dangerous hour
k = st.columns(4)
k[0].metric("Matching collisions", f"{n:,}")
k[1].metric("Killed or seriously injured", f"{(hour_sev[1].sum() + hour_sev[2].sum()) / all_sev:.1%}" if all_sev else "–",
            help="Share of collisions matching the weather, lighting, road and area filters that killed or seriously injured someone.")
k[2].metric("Busiest hour", f"{int(by_hour.argmax()):02d}:00" if n else "–")
k[3].metric("Most dangerous hour", f"{int(np.nanargmax(fatal_h)):02d}:00" if np.isfinite(fatal_h).any() else "–",
            help="The hour when a crash is most likely to be fatal, among hours with at least "
                 f"{MIN_COUNT} matching collisions.")

if all_sev == 0:
    st.info("No collisions match these filters. Try widening them.")
    st.stop()
if n == 0:
    st.info(f"No {sev.lower()} collisions match these filters, so the first two charts are empty. "
            "The charts of how serious crashes are still use all collisions that match.")

# ---------- when collisions happen ----------
# HOW MANY: bar charts by hour of day and by day of week
left, right = st.columns(2)
with left:
    st.subheader("How many: by hour of day")
    fig = px.bar(pd.DataFrame({"Hour": [f"{h:02d}" for h in range(24)], "Collisions": by_hour}), x="Hour", y="Collisions",
                 color_discrete_sequence=[COUNT_COLOUR])
    fig.update_layout(height=320, margin=dict(t=10, b=10))
    st.plotly_chart(fig, width="stretch")
with right:
    st.subheader("How many: by day of week")
    fig = px.bar(pd.DataFrame({"Day": [DAY_NAMES[i] for i in DAY_ORDER], "Collisions": by_wd[DAY_ORDER]}), x="Collisions",
                 y="Day", orientation="h", color_discrete_sequence=[COUNT_COLOUR])
    fig.update_layout(height=320, margin=dict(t=10, b=10), yaxis=dict(autorange="reversed", title=None))
    st.plotly_chart(fig, width="stretch")

# ---------- when collisions are most serious ----------
# HOW SERIOUS: written findings and a line chart of fatal and KSI share by hour
st.subheader("How serious: by hour of day")
if np.isfinite(fatal_h).sum() >= 2:
    worst, safest = int(np.nanargmax(fatal_h)), int(np.nanargmin(fatal_h))
    busiest = int(total_h.argmax())
    with st.container(border=True):
        st.markdown(f"A crash at **{worst:02d}:00** is **{fatal_h[worst] / fatal_h[safest]:.1f}× as likely to be fatal** "
                    f"as one at **{safest:02d}:00** ({fatal_h[worst]:.1f}% against {fatal_h[safest]:.1f}%). "
                    f"The busiest hour, {busiest:02d}:00, has {total_h[busiest]:,.0f} collisions but only "
                    f"{fatal_h[busiest]:.1f}% are fatal.")
        night = total_h[0:5].sum()
        if night >= MIN_COUNT and hour_sev[2].sum() > 0:
            st.markdown(f"Midnight to 5 am has **{night / total_h.sum():.1%} of these collisions** but "
                        f"**{hour_sev[2, 0:5].sum() / hour_sev[2].sum():.1%} of the fatal ones**: fewer people drive at night, "
                        "but a much larger share of night-time crashes are fatal.")
rate = pd.DataFrame({"Hour": [f"{h:02d}" for h in range(24)] * 2,
                     "Share (%)": np.concatenate([ksi_h, fatal_h]),
                     "Outcome": ["Killed or seriously injured"] * 24 + ["Fatal"] * 24,
                     "Collisions": np.concatenate([total_h, total_h])})
fig = px.line(rate, x="Hour", y="Share (%)", color="Outcome", markers=True, hover_data={"Collisions": ":,"},
              color_discrete_map={"Killed or seriously injured": KSI_COLOUR, "Fatal": FATAL_COLOUR})
fig.update_layout(height=340, margin=dict(t=10, b=10), yaxis=dict(ticksuffix="%", rangemode="tozero"),
                  legend=dict(orientation="h", y=1.08, title=None))
st.plotly_chart(fig, width="stretch")
st.caption(f"Hours with fewer than {MIN_COUNT} matching collisions are left out, because a few crashes can swing a percentage.")

# HOW SERIOUS: fatal share by day of week
st.subheader("How serious: by day of week")
day = pd.DataFrame({"Day": [DAY_NAMES[i] for i in DAY_ORDER], "Fatal (%)": fatal_d[DAY_ORDER],
                    "Collisions": total_d[DAY_ORDER]}).dropna()
if len(day) >= 2:
    hi, lo = day.loc[day["Fatal (%)"].idxmax()], day.loc[day["Fatal (%)"].idxmin()]
    most = day.loc[day["Collisions"].idxmax()]
    st.markdown(f"**{hi['Day']}** has the highest fatal share ({hi['Fatal (%)']:.2f}%), against {lo['Fatal (%)']:.2f}% "
                f"on {lo['Day']}. {most['Day']} has the most collisions ({most['Collisions']:,.0f}).")
    fig = px.bar(day, x="Fatal (%)", y="Day", orientation="h", text=day["Fatal (%)"].map("{:.2f}%".format),
                 hover_data={"Collisions": ":,"}, color_discrete_sequence=[FATAL_COLOUR])
    fig.update_layout(height=320, margin=dict(t=10, b=10), yaxis=dict(autorange="reversed", title=None),
                      xaxis=dict(ticksuffix="%"))
    st.plotly_chart(fig, width="stretch")

# ---------- compare conditions ----------
# COMPARE CONDITIONS: KSI share for each weather, lighting, road class or area value
st.subheader("Compare conditions: which make crashes more serious?")
dim = st.radio("Compare by", list(DIM_NAMES), format_func=DIM_NAMES.get, horizontal=True)
totals = hour_cube.sum(axis=-1)                           # severity × weather × lighting × road class × area
sub = totals[np.ix_(range(3), *[pick(d, keep_all=(d == dim)) for d in DIM_NAMES])]
axis = 1 + list(DIM_NAMES).index(dim)
per_value = sub.sum(axis=tuple(a for a in range(1, 5) if a != axis))   # severity × values of the chosen condition
fatal_v, ksi_v, total_v = shares(per_value)
comp = pd.DataFrame({DIM_NAMES[dim]: dims[dim], "Killed or seriously injured (%)": ksi_v, "Fatal (%)": fatal_v,
                     "Collisions": total_v}).dropna()
comp = comp[comp[DIM_NAMES[dim]] != "Other or unknown"].sort_values("Killed or seriously injured (%)", ascending=False)
if len(comp) >= 2:
    top, bottom = comp.iloc[0], comp.iloc[-1]
    st.markdown(f"With the other filters applied, **{top[DIM_NAMES[dim]]}** crashes kill or seriously injure someone "
                f"**{top['Killed or seriously injured (%)']:.1f}%** of the time, against "
                f"{bottom['Killed or seriously injured (%)']:.1f}% for **{bottom[DIM_NAMES[dim]]}**.")
    fig = px.bar(comp, x="Killed or seriously injured (%)", y=DIM_NAMES[dim], orientation="h",
                 text=comp["Killed or seriously injured (%)"].map("{:.1f}%".format),
                 hover_data={"Fatal (%)": ":.2f", "Collisions": ":,"}, color_discrete_sequence=[KSI_COLOUR])
    fig.update_layout(height=300, margin=dict(t=10, b=10), yaxis=dict(autorange="reversed", title=None),
                      xaxis=dict(ticksuffix="%"))
    st.plotly_chart(fig, width="stretch")
else:
    st.info(f"Too few collisions to compare by {DIM_NAMES[dim].lower()} with these filters. Try widening them.")

# ---------- download ----------
# Download the hour-by-hour numbers as a CSV file
table = pd.DataFrame({"Hour": [f"{h:02d}:00" for h in range(24)], "Slight": hour_sev[0], "Serious": hour_sev[1],
                      "Fatal": hour_sev[2], "Fatal (%)": np.round(fatal_h, 2), "Killed or seriously injured (%)": np.round(ksi_h, 1)})
st.download_button("Download these numbers (CSV)", table.to_csv(index=False), file_name="accident_explorer.csv",
                   mime="text/csv", icon=":material/download:")
st.caption("Based on 2021–2025 STATS19 collisions with complete weather, lighting, road class and area records. "
           "Busy times and places have more collisions mainly because more people travel then; the percentages show "
           "how serious crashes are once they happen.")
