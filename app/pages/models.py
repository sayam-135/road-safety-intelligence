# ===== pages/models.py: THE MODEL PERFORMANCE PAGE =====
# Shows results calculated once in notebooks 02, 03 and 05 (saved as metrics files and chart images).
import pandas as pd
import streamlit as st

import core


@st.cache_data
# Load the severity and forecast metrics files
def load():
    return core.load_json("severity_metrics.json", core.MODELS), core.load_json("forecast_metrics.json", core.MODELS)


m, fm = load()
test = pd.DataFrame(m["test_2025"]).T
val = pd.DataFrame(m["validation_2024"]).T
base = test.loc["Always Slight (baseline)"]

# Why accuracy misleads: the always-'Slight' baseline is very accurate but finds no fatal crashes
st.title("Why accuracy is the wrong score here")
st.write(f"A model that always says **Slight** is right **{base['accuracy']:.1%}** of the time on 2025 data and never finds "
         "a single fatal collision. So models are judged on **macro-F1**, **balanced accuracy** and how many Serious and "
         "Fatal collisions they catch (**recall**).")

# Number boxes: chosen model, its macro-F1 and fatal PR-AUC on 2025
c = st.columns(3)
best = m["best_model"]
c[0].metric("Chosen model", best, help="Chosen on 2024 (validation) before looking at 2025.")
c[1].metric("Macro-F1 on 2025", f"{test.loc[best, 'macro_f1']:.3f}", f"{test.loc[best, 'macro_f1'] - base['macro_f1']:+.3f} vs baseline")
c[2].metric("Fatal PR-AUC on 2025", f"{test.loc[best, 'pr_auc_fatal']:.3f}",
            f"{test.loc[best, 'pr_auc_fatal'] / m['class_balance']['test 2025'][2]:.1f}× chance", delta_color="off")

# Tables comparing every model on 2025 (test) and 2024 (validation)
COLS = {"accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy", "macro_f1": "Macro-F1",
        "recall_serious": "Serious recall", "recall_fatal": "Fatal recall", "pr_auc_fatal": "Fatal PR-AUC"}
tab_test, tab_val = st.tabs(["Test year 2025", "Validation year 2024"])
for tab, table in [(tab_test, test), (tab_val, val)]:
    with tab:
        show = table[list(COLS)].rename(columns=COLS)
        st.dataframe(show.style.format("{:.3f}", na_rep="–").highlight_max(axis=0, color="#cfe0f7",
                     subset=[c for c in show.columns if c != "Accuracy"]), width="stretch")

# Precision, recall and F1 for each severity, plus McNemar's test against the runner-up
st.subheader(f"Results for each severity ({best}, 2025)")
pc = pd.DataFrame(m["per_class_test_2025"]).T
pc.columns = ["Precision", "Recall", "F1", "Collisions in 2025"]
st.dataframe(pc.style.format({"Precision": "{:.1%}", "Recall": "{:.1%}", "F1": "{:.3f}", "Collisions in 2025": "{:,.0f}"}),
             width="stretch")
fat = m["per_class_test_2025"]["Fatal"]
st.caption(f"**Precision:** when the model says Fatal, how often it is right ({fat['precision']:.0%}). **Recall:** of all "
           f"real fatal collisions, how many it finds ({fat['recall']:.0%}). **F1** combines the two. Fatal is hard: only "
           f"{fat['support']:,} of {int(pc['Collisions in 2025'].sum()):,} collisions in 2025 were fatal, and many look "
           "like serious ones in the data. Guessing at random would give a fatal precision of about "
           f"{fat['support'] / pc['Collisions in 2025'].sum():.1%}.")

mc = m["mcnemar"]
st.caption(f"McNemar test, {best} vs {m['runner_up']} on 2025: {mc['b']:,} collisions where only {best} was right, "
           f"{mc['c']:,} where only {m['runner_up']} was right, p = {mc['p_value']:.2g}. This compares overall correctness, "
           "which is dominated by the Slight class.")

# Confusion matrix for 2025 and class balance by year
left, right = st.columns(2)
with left:
    st.subheader("Confusion matrix, 2025")
    st.image(str(core.MODELS / "confusion_matrix_test.png"))
    st.caption("Rows are the true severity. Read the Fatal row to see how many fatal collisions were flagged as Serious or Fatal.")
with right:
    st.subheader("Class balance by year")
    cb = pd.DataFrame(m["class_balance"], index=["Slight", "Serious", "Fatal"]).T
    st.dataframe(cb.style.format("{:.2%}"), width="stretch")
    st.caption("The Serious share rises each year, most likely because more police forces use injury-based reporting (CRASH). "
               "This makes the 2025 test year harder than the training years.")

# SHAP: what the model relies on most (images made in notebook 03)
st.subheader("What the model relies on (SHAP)")
st.image(str(core.MODELS / "shap_importance.png"))
with st.expander("How each factor pushes towards Fatal"):
    st.image(str(core.MODELS / "shap_beeswarm_fatal.png"))

# Forecast model results (used by Journey Risk) and the predicted vs actual chart
st.subheader("Forecast model (used by Journey Risk)")
t = pd.DataFrame(fm["test_2025"]).T
t.columns = ["Average error (MAE)", "Poisson deviance", "Average error on bank holidays"]
st.dataframe(t.style.format("{:.4f}").highlight_min(axis=0, color="#cfe0f7"), width="stretch")
bh = fm["bank_holiday_effect"]
st.caption(f"Tested on 2025. Lower is better. The model predicts collisions per ~20 km square per 4-hour slot, and beats "
           f"simply using the historical average by {fm['improvement_poisson_deviance_2025']:.1%} (Poisson deviance). "
           f"It learned the bank holiday effect: {bh['bank_holiday_monday']:.0f} collisions predicted on a bank holiday "
           f"Monday against {bh['normal_monday']:.0f} on a normal Monday.")
st.image(str(core.MODELS / "forecast_daily_2025.png"))
