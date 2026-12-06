# ===== pages/scenario_lab.py: THE SCENARIO LAB PAGE (what-if severity prediction) =====
# Uses the random forest (severity_model.joblib) through core.py, SHAP for explanations, Plotly for charts.
from datetime import date

import shap
import streamlit as st

import auth
import charts
import core
import db
import report


@st.cache_resource
# Load the saved model and its SHAP explainer once (cached)
def load_model():
    bundle = core.load_bundle()
    return bundle, shap.TreeExplainer(bundle["model"])


@st.cache_data
# Load the presets, readable labels, dashboard figures and model metrics once (cached)
def load_files():
    presets = core.load_json("scenario_presets.json")
    labels = core.readable_labels(core.load_json("feature_labels.json", core.MODELS), presets)
    return presets, labels, core.load_json("dashboard.json"), core.load_json("severity_metrics.json", core.MODELS)


bundle, explainer = load_model()
presets, labels, dashboard, metrics = load_files()
OPT = presets["options"]

# Questions a driver can answer about themselves and the road, mapped to the model's inputs.
# Choices shown in the form, and the model inputs each one stands for
MY_VEHICLE = {"Car": "veh_car", "Motorcycle": "veh_motorcycle", "Bicycle": "veh_pedal_cycle", "Van": "veh_van",
              "HGV (lorry)": "veh_hgv", "Bus or coach": "veh_bus", "E-scooter": "veh_escooter"}
CRASH_WITH = {"Another car": "veh_car", "A motorcycle": "veh_motorcycle", "A bicycle": "veh_pedal_cycle",
              "A van": "veh_van", "An HGV (lorry)": "veh_hgv", "A bus or coach": "veh_bus",
              "A pedestrian": "pedestrian", "Nothing else (e.g. leaving the road)": "alone"}
AGE = ["Under 25", "25 to 69", "70 or over"]
WHERE = {"Open road (not at a junction)": "Not at a junction", "T-junction": "T or staggered junction",
         "Crossroads": "Crossroads", "Roundabout": "Roundabout", "Driveway or entrance": "Private drive or entrance",
         "Junction with more than four roads": "More than four arms", "Other junction": "Other junction"}

# Ready-made example scenarios
PRESETS = {
    "A": dict(first_road_class="A road", road_type="Single carriageway", speed_limit=30, area="Urban",
              where="T-junction", light="Daylight", weather="Fine", surface="Dry",
              day=date(2026, 12, 26), hour=14, mine="Car", other="Another car", age="25 to 69"),
    "B": dict(first_road_class="A road", road_type="Single carriageway", speed_limit=60, area="Rural",
              where="Open road (not at a junction)", light="Dark, no street lighting", weather="Rain", surface="Wet or damp",
              day=date(2026, 12, 26), hour=23, mine="Car", other="A motorcycle", age="25 to 69"),
}


# Turn 'my vehicle', 'what I might crash with' and 'my age' into model inputs
def involvement(mine, other, age):
    """Turn 'my vehicle', 'what I might crash with' and 'my age' into the model's inputs."""
    vehicles = {MY_VEHICLE[mine]}
    target = CRASH_WITH[other]
    if target not in ("pedestrian", "alone"):
        vehicles.add(target)
    return dict(vehicles=sorted(vehicles), pedestrian_involved=target == "pedestrian",
                number_of_vehicles=1 if target in ("pedestrian", "alone") else 2,
                young_driver=age == "Under 25", older_driver=age == "70 or over")


# THE FORM: all the inputs for one scenario (road, speed, junction, lighting, weather, surface, time, vehicles)
def scenario_form(key, d):
    """Inputs for one scenario. Returns the answers in model terms."""
    def pick(label, options, default, k, help=None):
        keys = list(options)
        return st.selectbox(label, keys, index=keys.index(default), key=f"{key}_{k}", help=help)

    with st.expander("Road", expanded=True):
        c1, c2 = st.columns(2)
        road_class = pick("Road class", OPT["first_road_class"], d["first_road_class"], "rc",
                          help="How important the road is. Motorway: M roads such as the M1. A road: main roads between "
                               "towns. B and C roads: smaller roads. Unclassified: minor local streets.")
        with c1:
            road_type = pick("Road type", OPT["road_type"], d["road_type"], "rt",
                             help="Single carriageway: one road with traffic both ways. Dual carriageway: two separate "
                                  "roads, one each way, with a barrier between. Slip road: the road for joining or leaving a motorway.")
            speed = st.selectbox("Speed limit (mph)", OPT["speed_limit"], index=OPT["speed_limit"].index(d["speed_limit"]), key=f"{key}_sl",
                                 help="The road's legal limit, not how fast a car was going. 70 mph is the highest limit in the UK.")
        with c2:
            area = pick("Area", OPT["urban_or_rural_area"], d["area"], "ar")
            where = pick("Where on the road", WHERE, d["where"], "jn",
                         help="On an open stretch of road, or where roads meet. If you're not sure, keep 'Open road'.")
    with st.expander("Conditions and time", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            light = pick("Lighting", OPT["light_conditions"], d["light"], "lt")
            weather = pick("Weather", OPT["weather_conditions"], d["weather"], "wx")
        with c2:
            surface = pick("Road surface", OPT["road_surface_conditions"], d["surface"], "sf")
            day = st.date_input("Date", d["day"], key=f"{key}_day", format="DD/MM/YYYY")
            st.caption(core.day_name(day))
        hour = st.slider("Time of day", 0, 23, d["hour"], format="%d:00", key=f"{key}_hr")
    with st.expander("You, and what you might crash with", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            mine = pick("Your vehicle", MY_VEHICLE, d["mine"], "mine")
            age = st.radio("Your age", AGE, index=AGE.index(d["age"]), horizontal=True, key=f"{key}_age")
        with c2:
            other = pick("If you crashed, what with?", CRASH_WITH, d["other"], "other",
                         help="You can't know this in advance, so this is a 'what if'. The chart under the result "
                              "shows how the risk changes for every option.")

    return dict(
        first_road_class=OPT["first_road_class"][road_class], road_type=OPT["road_type"][road_type],
        speed_limit=speed, urban_or_rural_area=OPT["urban_or_rural_area"][area], junction=WHERE[where],
        light_conditions=OPT["light_conditions"][light], weather_conditions=OPT["weather_conditions"][weather],
        road_surface_conditions=OPT["road_surface_conditions"][surface], day=day, hour=hour,
        mine=mine, other=other, age=age, **involvement(mine, other, age),
        answers=[("Road class", road_class), ("Road type", road_type), ("Speed limit", f"{speed} mph"), ("Area", area),
                 ("Where on the road", where), ("Lighting", light), ("Weather", weather), ("Road surface", surface),
                 ("Date and time", f"{day:%A %d %B %Y}, {hour:02d}:00"), ("Your vehicle", mine), ("Your age", age),
                 ("If you crashed, what with?", other)],
    )


# The biggest SHAP pushes up and down, in words (used in the PDF report)
def top_factors(contrib, X, n_up=4, n_down=3):
    """The biggest SHAP pushes on the fatal score, as (readable text, points), for the PDF report."""
    order = contrib.sort_values(ascending=False)
    up = [(core.describe(f, X.iloc[0][f], labels), v * 100) for f, v in order.items() if v > 0][:n_up]
    down = [(core.describe(f, X.iloc[0][f], labels), v * 100) for f, v in order[::-1].items() if v < 0][:n_down]
    return up, down


# SHOW A RESULT: check -> build inputs -> predict -> probabilities, 'times the average', SHAP bars, save, PDF
def show_result(s, title):
    for w in core.check_scenario(s):
        st.warning(w)
    X = core.build_row(s, presets, bundle)
    r = core.predict(bundle, X)
    p = r["proba"]

    st.subheader(title)
    charts.risk_metrics(r, bundle["class_priors"])
    charts.probability_bars(p, bundle["labels"], key=f"p_{title}")
    st.caption(f"Model: {bundle['model_name']}. The tuned decision rule classes this scenario as **{r['rule_class']}**.")

    rows = []
    for option in CRASH_WITH:
        alt = dict(s, other=option, **involvement(s["mine"], option, s["age"]))
        ra = core.predict(bundle, core.build_row(alt, presets, bundle))
        rows.append((option, ra["ksi"], ra["proba"][2]))
    with st.expander("Not sure what you might crash with? Compare them all"):
        charts.crash_with_bars(rows, s["other"], key=f"cw_{title}")

    target = st.radio("Explain the chance of", ["Fatal", "Serious"], horizontal=True, key=f"t_{title}")
    contrib = core.shap_for(explainer, X, bundle["labels"].index(target))
    charts.shap_bars(contrib, X, labels, target, key=f"s_{title}")

    user = auth.current_user()
    up, down = top_factors(core.shap_for(explainer, X, 2), X)
    pdf = report.scenario_report(s["answers"], r, up, down, rows, s["other"], report.scenario_context(s, dashboard),
                                 report.model_facts(bundle, metrics), user["name"] if user else None)
    st.session_state[f"pdf_scenario_{title}"] = pdf          # the Reports page offers it again
    st.download_button("Download PDF report", pdf, file_name=f"scenario_report_{title.lower().replace(' ', '_')}.pdf",
                       mime="application/pdf", icon=":material/download:", key=f"dl_{title}")
    if user:
        light = [k for k, v in OPT["light_conditions"].items() if v == s["light_conditions"]][0].lower()
        default_name = f"{s['speed_limit']} mph, {light}"
        c1, c2 = st.columns([3, 1])
        name = c1.text_input("Name", default_name, key=f"name_{title}", label_visibility="collapsed")
        if c2.button("Save scenario", key=f"save_{title}"):
            db.save_scenario(user["id"], name, s, float(p[2]), float(r["ksi"]))
            st.success("Saved to **My saved items**.")
    return r


# ----- the page itself -----
st.title("Scenario Lab")
st.write("A **what-if** tool: describe a road, the conditions and your vehicle, and see how serious a crash there would "
         "likely be, and why. You only need to know about yourself and the road. Anything you're unsure of, leave as it is. "
         "For a real trip, **Journey Risk** fills in the road details for you.")
# One scenario, or two side by side when 'Compare two scenarios' is switched on
compare = st.toggle("Compare two scenarios", value=False)

if compare:
    ca, cb = st.columns(2)
    with ca:
        st.markdown("#### Scenario A")
        sa = scenario_form("A", PRESETS["A"])
    with cb:
        st.markdown("#### Scenario B")
        sb = scenario_form("B", PRESETS["B"])
    st.divider()
    ra_col, rb_col = st.columns(2)
    with ra_col:
        ra = show_result(sa, "Scenario A")
    with rb_col:
        rb = show_result(sb, "Scenario B")
    diff = (rb["ksi"] - ra["ksi"]) * 100
    st.info(f"Scenario B's chance of a death or serious injury is **{diff:+.1f} percentage points** compared with A "
            f"({rb['ksi']:.1%} vs {ra['ksi']:.1%}). Fatal: {rb['proba'][2]:.2%} vs {ra['proba'][2]:.2%}.")
else:
    left, right = st.columns([1, 1])
    with left:
        sa = scenario_form("A", PRESETS["B"])
    with right:
        show_result(sa, "Result")

# Note at the bottom: probabilities are corrected to real collision rates
st.caption("Probabilities are corrected for the class weighting used in training, so they match real collision rates. "
           "Based on police-reported collisions in Great Britain, 2021–2025. This is a research prototype, "
           "not a prediction that any person will crash.")
