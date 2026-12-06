# ===== pages/dashboard.py: THE DASHBOARD PAGE =====
# Reads summary files made in Colab (notebooks 04 and 07) and draws charts with Plotly. No model is used here.
import pandas as pd
import plotly.express as px
import streamlit as st

import core

SEV = ["Slight", "Serious", "Fatal"]
SEV_COLOURS = {"Slight": "#d99a00", "Serious": "#d9621a", "Fatal": "#c8102e"}


@st.cache_data
# Load the three summary files once (cached): dashboard.json, hotspots.json, casualties.json
def load():
    return core.load_json("dashboard.json"), core.load_json("hotspots.json"), core.load_json("casualties.json")


d, hot, cas = load()


# Fatal share = fatal / all collisions; KSI share = (serious + fatal) / all
def fatal_share(counts):
    return counts[2] / sum(counts)


def ksi_share(counts):
    return (counts[1] + counts[2]) / sum(counts)


# HEADLINE: bank holiday drop (vs Monday-Thursday) and how much more likely rural crashes are to be fatal
total, sev = d["total"], d["severity"]
avg_fatal = sev[2] / total
bh_drop = 1 - d["per_day"]["Bank holiday"] / d["per_day"]["Mon–Thu"]
rural_x = fatal_share(d["area"]["Rural"]) / fatal_share(d["area"]["Urban"])

st.title(f"Bank holidays see {bh_drop:.0%} fewer collisions, but rural crashes are {rural_x:.1f}× as likely to be fatal")
st.write("All police-reported road collisions in Great Britain, 2021–2025 (DfT STATS19).")

# Five number boxes: total, slight, serious, fatal, killed or seriously injured
c = st.columns(5)
c[0].metric("Collisions", f"{total:,}")
c[1].metric("Slight", f"{sev[0]:,}", f"{sev[0]/total:.1%} of all", delta_color="off")
c[2].metric("Serious", f"{sev[1]:,}", f"{sev[1]/total:.1%} of all", delta_color="off")
c[3].metric("Fatal", f"{sev[2]:,}", f"{sev[2]/total:.1%} of all", delta_color="off")
c[4].metric("Killed or seriously injured", f"{(sev[1]+sev[2])/total:.1%}")

# Charts: collisions per year, and average collisions per day by type of day
left, right = st.columns(2)
with left:
    st.subheader("Collisions per year")
    yr = pd.DataFrame([{"Year": y, "Severity": SEV[k], "Collisions": v} for y, cnt in d["by_year"].items() for k, v in enumerate(cnt)])
    fig = px.bar(yr, x="Year", y="Collisions", color="Severity", color_discrete_map=SEV_COLOURS, category_orders={"Severity": SEV})
    fig.update_layout(height=340, margin=dict(t=10, b=10), legend=dict(orientation="h", y=1.1, title=None))
    st.plotly_chart(fig, width="stretch")
with right:
    st.subheader("Average collisions per day")
    pdy = pd.DataFrame({"Day": list(d["per_day"]), "Per day": list(d["per_day"].values())})
    fig = px.bar(pdy, x="Per day", y="Day", orientation="h", text="Per day",
                 color=pdy["Day"].isin(["Bank holiday", "Christmas Day"]).map({True: "#00703c", False: "#1d4f9c"}),
                 color_discrete_map="identity")
    fig.update_layout(height=340, margin=dict(t=10, b=10), yaxis=dict(autorange="reversed", title=None), showlegend=False)
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Days counted: {', '.join(f'{k} {v}' for k, v in d['days_counted'].items())}.")

# Charts: share of collisions that are fatal by condition, and by what is involved
left, right = st.columns(2)
with left:
    st.subheader("Share of collisions that are fatal, by condition")
    cond = {
        "Urban roads": d["area"]["Urban"], "Rural roads": d["area"]["Rural"],
        "Daylight": d["lighting"]["Daylight"], "Dark, unlit or none": d["lighting"]["Dark, unlit or none"],
        "20 mph": d["speed_limit"]["20"], "30 mph": d["speed_limit"]["30"], "60 mph": d["speed_limit"]["60"],
        "70 mph": d["speed_limit"]["70"], "Rain": d["weather"]["Rain"], "Fog or mist": d["weather"]["Fog or mist"],
    }
    df = pd.DataFrame({"Condition": list(cond), "Fatal %": [fatal_share(v) * 100 for v in cond.values()]})
    fig = px.bar(df, x="Fatal %", y="Condition", orientation="h", text=df["Fatal %"].map("{:.2f}%".format),
                 color=(df["Fatal %"] > avg_fatal * 100).map({True: "#c8102e", False: "#8a96a8"}), color_discrete_map="identity")
    fig.add_vline(x=avg_fatal * 100, line_dash="dash", annotation_text=f"all collisions {avg_fatal:.2%}")
    fig.update_layout(height=400, margin=dict(t=10, b=10), yaxis=dict(autorange="reversed", title=None), showlegend=False)
    st.plotly_chart(fig, width="stretch")
with right:
    st.subheader("Share that are fatal, by what is involved")
    inv = pd.DataFrame({"Involved": list(d["involved"]), "Fatal %": [fatal_share(v) * 100 for v in d["involved"].values()],
                        "Collisions": [sum(v) for v in d["involved"].values()]}).sort_values("Fatal %", ascending=False)
    fig = px.bar(inv, x="Fatal %", y="Involved", orientation="h", text=inv["Fatal %"].map("{:.2f}%".format),
                 hover_data={"Collisions": ":,"},
                 color=(inv["Fatal %"] > avg_fatal * 100).map({True: "#c8102e", False: "#8a96a8"}), color_discrete_map="identity")
    fig.add_vline(x=avg_fatal * 100, line_dash="dash")
    fig.update_layout(height=400, margin=dict(t=10, b=10), yaxis=dict(autorange="reversed", title=None), showlegend=False)
    st.plotly_chart(fig, width="stretch")

# WHO GETS HURT: casualties by road user and age (from the casualty file, notebook 07)
st.subheader("Who gets hurt")
users = pd.DataFrame({"Road user": list(cas["road_user"]),
                      "KSI %": [ksi_share(v) * 100 for v in cas["road_user"].values()],
                      "Casualties": [sum(v) for v in cas["road_user"].values()],
                      "Killed": [v[2] for v in cas["road_user"].values()]})
users = users[users["Road user"] != "Other or unknown"].sort_values("KSI %", ascending=False)
avg_ksi = ksi_share(cas["severity"])
moto_x = ksi_share(cas["road_user"]["Motorcyclist"]) / ksi_share(cas["road_user"]["Car occupant"])
old_x = fatal_share(cas["age"]["75+"]) / fatal_share(cas["age"]["25-39"])
st.write(f"The collision file counts crashes; the casualty file counts the **{cas['total']:,} people hurt** in them. "
         f"When hurt, a motorcyclist is **{moto_x:.1f}× as likely** as a car occupant to be killed or seriously injured, "
         f"and someone aged 75 or over is **{old_x:.1f}× as likely** to die as someone aged 25 to 39.")

left, right = st.columns(2)
with left:
    st.markdown("**Share of casualties killed or seriously injured, by road user**")
    fig = px.bar(users, x="KSI %", y="Road user", orientation="h", text=users["KSI %"].map("{:.0f}%".format),
                 hover_data={"Casualties": ":,", "Killed": ":,"},
                 color=(users["KSI %"] > avg_ksi * 100).map({True: "#c8102e", False: "#8a96a8"}), color_discrete_map="identity")
    fig.add_vline(x=avg_ksi * 100, line_dash="dash", annotation_text=f"all casualties {avg_ksi:.0%}")
    fig.update_layout(height=360, margin=dict(t=10, b=10), yaxis=dict(autorange="reversed", title=None), showlegend=False,
                      xaxis_title="% killed or seriously injured")
    st.plotly_chart(fig, width="stretch")
    st.caption("Red: above the average for all casualties. Pedestrians, cyclists, motorcyclists and e-scooter riders "
               "have no vehicle around them to absorb the impact.")
with right:
    st.markdown("**By age**")
    who = st.selectbox("Road user", ["Everyone"] + list(users["Road user"]), label_visibility="collapsed")
    ages = cas["age"] if who == "Everyone" else cas["age_by_user"][who]
    age = pd.DataFrame({"Age": list(ages), "Fatal per 1,000": [fatal_share(v) * 1000 for v in ages.values()],
                        "KSI %": [ksi_share(v) * 100 for v in ages.values()], "Casualties": [sum(v) for v in ages.values()]})
    fig = px.bar(age, x="Age", y="Fatal per 1,000", text=age["Fatal per 1,000"].map("{:.0f}".format),
                 hover_data={"Casualties": ":,", "KSI %": ":.1f"}, color_discrete_sequence=["#1d4f9c"])
    fig.update_layout(height=320, margin=dict(t=10, b=10), xaxis_title="Age of the person hurt",
                      yaxis_title="Deaths per 1,000 people hurt")
    st.plotly_chart(fig, width="stretch")
    st.caption("Older people are far more likely to die from the same injuries, because the body is more fragile. "
               "Small groups (for example e-scooter riders over 75) can jump around, so check the number of casualties "
               "when you hover.")

# Number boxes: drivers, passengers and pedestrians hurt, and share who are male
c = st.columns(4)
role = cas["role"]
c[0].metric("Drivers and riders hurt", f"{sum(role['Driver or rider']):,}")
c[1].metric("Passengers hurt", f"{sum(role['Passenger']):,}")
c[2].metric("Pedestrians hurt", f"{sum(role['Pedestrian']):,}")
male = sum(cas["sex"]["Male"]) / (sum(cas["sex"]["Male"]) + sum(cas["sex"]["Female"]))
c[3].metric("Male", f"{male:.0%} of casualties",
            help=f"{fatal_share(cas['sex']['Male']):.1%} of male casualties died, against "
                 f"{fatal_share(cas['sex']['Female']):.1%} of female casualties.")

# WHERE: how concentrated collisions are (half happen in a small share of areas) + link to the Accident Map
st.subheader("Where collisions happen")
cells = pd.DataFrame(hot["cells"], columns=["lat", "lon", "collisions", "ksi"]).sort_values("collisions", ascending=False)
half = (cells["collisions"].cumsum() < cells["collisions"].sum() / 2).sum() + 1   # fewest areas holding half of all collisions
with st.container(border=True):
    st.markdown(f"Collisions are concentrated: **half of all collisions happened in just {half / len(cells):.0%} of areas** "
                f"({half:,} of {len(cells):,} areas about 6 km across), mostly in big towns and cities where traffic is busiest.")
    st.write("Use the Accident Map to filter by year, severity, weather, road and lighting, find the worst areas, "
             "and see each fatal collision.")
    st.page_link("pages/accident_map.py", label="Open the Accident Map", icon=":material/map:")
