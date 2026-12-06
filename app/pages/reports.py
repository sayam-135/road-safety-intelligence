# ===== pages/reports.py: REPORTS AND METHOD PAGE =====
# Download the latest PDF reports, and read the method in plain language.
import pandas as pd
import streamlit as st

import core


@st.cache_data
# Load the files used for the facts on this page
def load_files():
    return (core.load_json("dashboard.json"), core.load_json("severity_metrics.json", core.MODELS),
            core.load_json("forecast_metrics.json", core.MODELS))


dash, metrics, fmetrics = load_files()
bundle = core.load_bundle()

st.title("Reports & Method")
st.write("Download PDF reports of your results, and read how the website's predictions are made.")
tab_reports, tab_method = st.tabs(["Your reports", "How it works"])

# Tab 1: download the latest scenario and journey reports made in this visit
with tab_reports:
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("Scenario report")
            st.write("Your scenario, the chance of each outcome, the factors behind it, what changes if the crash "
                     "involved something else, and real figures for similar collisions.")
            found = [(t, st.session_state[f"pdf_scenario_{t}"]) for t in ("Result", "Scenario A", "Scenario B")
                     if f"pdf_scenario_{t}" in st.session_state]
            for title, pdf in found:
                name = "Download scenario report" if title == "Result" else f"Download {title} report"
                st.download_button(name, pdf, file_name=f"scenario_report_{title.lower().replace(' ', '_')}.pdf",
                                   mime="application/pdf", icon=":material/download:", key=f"rep_{title}")
            if not found:
                st.info("Try a scenario first, then come back here.")
                st.page_link("pages/scenario_lab.py", label="Open Scenario Lab", icon=":material/science:")
    with c2:
        with st.container(border=True):
            st.subheader("Journey report")
            st.write("Your trip, the expected number of crashes compared with a normal weekday, each stretch of the "
                     "route, and where to take most care.")
            if "pdf_journey" in st.session_state:
                st.download_button("Download journey report", st.session_state["pdf_journey"], file_name="journey_report.pdf",
                                   mime="application/pdf", icon=":material/download:", key="rep_journey")
            else:
                st.info("Check a journey first, then come back here.")
                st.page_link("pages/journey.py", label="Open Journey Risk", icon=":material/route:")
    st.caption("Reports are made from your most recent result in this visit. You can also download them straight from "
               "the Scenario Lab and Journey Risk pages.")

# Tab 2: how it works - data, prediction, explanation, forecasting, limitations
with tab_method:
    st.subheader("1. The data")
    st.write(f"Police-reported road collisions in Great Britain from the Department for Transport (STATS19), "
             f"2021 to 2025: **{dash['total']:,} collisions**, joined with the vehicle and casualty files so each "
             "collision knows, for example, whether a motorcycle or a pedestrian was involved. The data is open "
             "(Open Government Licence) and contains no names or addresses.")

    st.subheader("2. Predicting how serious a crash would be")
    st.write("Each collision is labelled **Slight**, **Serious** or **Fatal**. Only things known *before* the crash are "
             "used (road, speed limit, light, weather, time, vehicles involved). Things recorded afterwards, like the "
             "number of casualties, are left out, because using them would be cheating.")
    st.write("- The models learn from **2021–2023**, are compared on **2024**, and are tested once on **2025**, "
             "so the test is on years the model has never seen.\n"
             "- Fatal crashes are only about 1.5% of the data, so rare outcomes are given more weight while training, "
             "and the probabilities are then corrected back so they match real collision rates.\n"
             "- A simple baseline that always says *Slight* is included, to show the models learn something real.")
    test = pd.DataFrame(metrics["test_2025"]).T[["macro_f1", "recall_serious", "recall_fatal", "accuracy"]]
    test.columns = ["Macro-F1", "Serious found", "Fatal found", "Accuracy"]
    st.dataframe(test.style.format({"Macro-F1": "{:.3f}", "Serious found": "{:.0%}", "Fatal found": "{:.0%}",
                                    "Accuracy": "{:.0%}"}), width="stretch")
    st.caption(f"Results on 2025. The website uses the **{bundle['model_name']}**, the best on 2024. Accuracy is "
               "misleading here (always guessing Slight scores well), so models are compared on macro-F1, the average "
               "score across the three outcomes. More on the **Model Performance** page.")

    st.subheader("3. Explaining each prediction")
    st.write("SHAP values show how much each input pushed a prediction up or down, for example *the 60 mph speed limit "
             "raised the fatal score*. They describe what the model relies on, which is not the same as what causes crashes.")

    st.subheader("4. Forecasting the number of crashes on a journey")
    st.write("Britain is split into squares of about 20 km. A second model predicts how many collisions happen in each "
             "square in each 4-hour slot, using the time, day of the week, month and bank holidays. Journey Risk compares "
             "your trip with a normal weekday at the same times.")
    bh = fmetrics["bank_holiday_effect"]
    st.write(f"- On 2025 it was **{fmetrics['improvement_poisson_deviance_2025']:.1%} better** than using the historical "
             f"average.\n- It learned the bank holiday effect: about **{bh['bank_holiday_monday']:.0f}** collisions are "
             f"predicted on a bank holiday Monday, against **{bh['normal_monday']:.0f}** on a normal Monday.")

    st.subheader("5. Limitations")
    st.write("- Great Britain only: Northern Ireland is not included in STATS19.\n"
             "- Only collisions reported to the police are included; many slight ones are never reported.\n"
             "- Severity also depends on things the data doesn't record, such as speed at impact and seatbelt use, so "
             "predictions describe typical patterns, not a particular crash.\n"
             "- More police forces now use a reporting system (CRASH) that classes more injuries as serious, which "
             "probably explains why recent years look slightly more serious.\n"
             "- Journey Risk assumes speed limits from the road type and uses no live traffic, roadworks or weather.\n"
             "- This is a student research prototype. It is **not** a safety guarantee or a prediction that anyone will crash.")
