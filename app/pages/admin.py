from datetime import datetime

import pandas as pd
import streamlit as st

import auth
import core
import db

me = auth.require_admin()
st.title("Admin panel")

s = db.stats()
c = st.columns(5)
c[0].metric("Users", s["users"])
c[1].metric("Administrators", s["admins"])
c[2].metric("Saved journeys", s["journeys"])
c[3].metric("Saved scenarios", s["scenarios"])
c[4].metric("Alerts sent", s["notifications"])

users_tab, models_tab, data_tab = st.tabs(["Users", "Models", "Check a new data file"])

with users_tab:
    users = db.list_users()
    st.dataframe(pd.DataFrame(users)[["username", "name", "email", "role", "journeys", "scenarios", "created_at"]],
                 hide_index=True, width="stretch")
    st.markdown("**Change a user**")
    pick = st.selectbox("User", users, format_func=lambda u: f"{u['username']} ({u['role']})")
    c1, c2 = st.columns(2)
    with c1:
        new_role = st.radio("Role", ["user", "admin"], index=["user", "admin"].index(pick["role"]), horizontal=True)
        if st.button("Save role"):
            if pick["id"] == me["id"] and new_role != "admin":
                st.error("You can't remove your own admin role.")
            elif pick["role"] == "admin" and new_role == "user" and db.admin_count() <= 1:
                st.error("There must always be at least one administrator.")
            else:
                db.set_role(pick["id"], new_role)
                st.success(f"{pick['username']} is now {new_role}.")
                st.rerun()
    with c2:
        sure = st.checkbox(f"Yes, delete {pick['username']} and everything they saved")
        if st.button("Delete user", disabled=not sure):
            if pick["id"] == me["id"]:
                st.error("You can't delete your own account here.")
            else:
                db.delete_user(pick["id"])
                st.success("User deleted.")
                st.rerun()

with models_tab:
    st.markdown("The website uses the models trained in the Colab notebooks. To retrain, run notebooks 01–05 with the new "
                "data, then replace the files in the `models` folder. Training needs more memory than the website server has, "
                "so it isn't done here.")
    sev = core.load_json("severity_metrics.json", core.MODELS)
    fc = core.load_json("forecast_metrics.json", core.MODELS)
    best = sev["best_model"]
    t = sev["test_2025"][best]
    st.markdown(f"**Severity model:** {best}, trained on 2021–2023 · on 2025: macro-F1 **{t['macro_f1']:.3f}**, "
                f"Serious recall **{t['recall_serious']:.1%}**, Fatal recall **{t['recall_fatal']:.1%}**")
    st.markdown(f"**Forecast model:** gradient boosting (Poisson), trained on 2021–2023 · on 2025: "
                f"**{fc['improvement_poisson_deviance_2025']:+.1%}** better than the historical average")
    files = [{"File": f.name, "Size (MB)": round(f.stat().st_size / 1e6, 2),
              "Last updated": datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M")}
             for f in sorted(core.MODELS.glob("*"))]
    st.dataframe(pd.DataFrame(files), hide_index=True, width="stretch")

with data_tab:
    st.markdown("Upload a new STATS19 **collision** file (for example, next year's release) to check it is usable before "
                "retraining. Nothing is changed on the website.")
    REQUIRED = ["collision_index", "collision_year", "longitude", "latitude", "collision_severity", "date", "time",
                "speed_limit", "light_conditions", "weather_conditions", "road_surface_conditions", "urban_or_rural_area"]
    up = st.file_uploader("Collision CSV", type="csv")
    if up:
        header = pd.read_csv(up, nrows=0).columns.tolist()
        missing = [c for c in REQUIRED if c not in header]
        if missing:
            st.error("This file is missing columns the models need: " + ", ".join(missing))
        else:
            up.seek(0)
            df = pd.read_csv(up, usecols=REQUIRED, low_memory=False)
            sev_counts = df["collision_severity"].value_counts().reindex([3, 2, 1], fill_value=0)
            c = st.columns(4)
            c[0].metric("Collisions", f"{len(df):,}")
            c[1].metric("Years", f"{df['collision_year'].min()}–{df['collision_year'].max()}")
            c[2].metric("Fatal share", f"{sev_counts[1] / len(df):.2%}")
            c[3].metric("Missing location", f"{df['latitude'].isna().mean():.1%}")
            dup = df["collision_index"].duplicated().sum()
            (st.success if dup == 0 else st.warning)(f"{dup:,} duplicate collision IDs.")
            st.dataframe(pd.DataFrame({"Slight": [sev_counts[3]], "Serious": [sev_counts[2]], "Fatal": [sev_counts[1]]}),
                         hide_index=True)
            st.info("The file looks usable. Next: put it in Google Drive with the vehicle and casualty files and rerun the notebooks.")
