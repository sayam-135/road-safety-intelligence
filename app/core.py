"""Shared logic for the website: loading the model and data files, turning a scenario into model
features, predicting with honest probabilities, and SHAP explanations. No Streamlit code here, so it
can be unit-tested on its own."""
from datetime import date
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
APP_DATA = ROOT / "app_data"

# England and Wales bank holidays (gov.uk/bank-holidays), including future years for scenarios.
BANK_HOLIDAYS = {date.fromisoformat(d) for d in """
2021-01-01 2021-04-02 2021-04-05 2021-05-03 2021-05-31 2021-08-30 2021-12-27 2021-12-28
2022-01-03 2022-04-15 2022-04-18 2022-05-02 2022-06-02 2022-06-03 2022-08-29 2022-09-19 2022-12-26 2022-12-27
2023-01-02 2023-04-07 2023-04-10 2023-05-01 2023-05-08 2023-05-29 2023-08-28 2023-12-25 2023-12-26
2024-01-01 2024-03-29 2024-04-01 2024-05-06 2024-05-27 2024-08-26 2024-12-25 2024-12-26
2025-01-01 2025-04-18 2025-04-21 2025-05-05 2025-05-26 2025-08-25 2025-12-25 2025-12-26
2026-01-01 2026-04-03 2026-04-06 2026-05-04 2026-05-25 2026-08-31 2026-12-25 2026-12-28
2027-01-01 2027-03-26 2027-03-29 2027-05-03 2027-05-31 2027-08-30 2027-12-27 2027-12-28
""".split()}


def load_bundle(models_dir=MODELS):
    return joblib.load(models_dir / "severity_model.joblib")


def load_json(name, folder=APP_DATA):
    return json.loads((folder / name).read_text(encoding="utf-8"))


def readable_labels(labels, presets):
    """Add junction names from the presets, so explanations say 'Crossroads' instead of 'code 16'."""
    out = {"names": dict(labels["names"]), "codes": dict(labels["codes"])}
    out["codes"]["second_road_class"] = dict(out["codes"].get("second_road_class", {}), **{"0": "none (not at a junction)"})
    out["codes"]["junction_detail"] = {str(int(v["junction_detail"])): k for k, v in presets["junction_presets"].items()
                                       if k != "Roundabout" and v.get("junction_detail") is not None}
    return out


def calendar_features(day: date, hour: int) -> dict:
    """STATS19 codes day_of_week as 1 = Sunday ... 7 = Saturday."""
    stats19_dow = (day.isoweekday() % 7) + 1
    return {
        "day_of_week": stats19_dow, "hour": hour, "month": day.month,
        "is_weekend": int(stats19_dow in (1, 7)),
        "is_bank_holiday": int(day in BANK_HOLIDAYS),
        "is_christmas_day": int(day.month == 12 and day.day == 25),
    }


def build_row(s: dict, presets: dict, bundle: dict) -> pd.DataFrame:
    """Turn a scenario (the form's answers) into exactly one row of model features.

    s keys: first_road_class, road_type, speed_limit, urban_or_rural_area, junction (preset label),
    light_conditions, weather_conditions, road_surface_conditions, day (date), hour,
    vehicles (list of feature names), pedestrian_involved, number_of_vehicles, young_driver, older_driver
    """
    row = dict(presets["fixed_defaults"])
    row.update({k: s[k] for k in ("first_road_class", "road_type", "speed_limit", "urban_or_rural_area",
                                  "light_conditions", "weather_conditions", "road_surface_conditions")})
    j = presets["junction_presets"][s["junction"]]
    for k in ("junction_detail", "junction_control", "second_road_class", "road_type"):
        if k in j:
            row[k] = j[k]
    if s["first_road_class"] == 1:            # motorways are trunk roads
        row["trunk_road_flag"] = 1
    row.update(calendar_features(s["day"], s["hour"]))
    for v in ("veh_car", "veh_motorcycle", "veh_pedal_cycle", "veh_van", "veh_hgv", "veh_bus", "veh_escooter"):
        row[v] = int(v in s["vehicles"])
    row["pedestrian_involved"] = int(s["pedestrian_involved"])
    row["number_of_vehicles"] = int(s["number_of_vehicles"])
    row["single_vehicle"] = int(s["number_of_vehicles"] == 1)
    row["young_driver"] = int(s["young_driver"])
    row["older_driver"] = int(s["older_driver"])

    missing = [f for f in bundle["features"] if f not in row]
    for f in missing:                          # safety net: should be empty
        row[f] = bundle["defaults"].get(f)
    X = pd.DataFrame([{f: row[f] for f in bundle["features"]}], dtype="float64")
    if bundle.get("fill_minus_one"):
        X = X.fillna(-1)
    return X


def check_scenario(s: dict) -> list:
    """Warnings for combinations that don't make sense."""
    w = []
    if s["first_road_class"] == 1 and s["speed_limit"] < 50:
        w.append("Motorways in the data almost always have a 50–70 mph limit.")
    if s["first_road_class"] == 1 and ("veh_pedal_cycle" in s["vehicles"] or s["pedestrian_involved"]):
        w.append("Bicycles and pedestrians are not normally allowed on motorways.")
    dark = s["light_conditions"] != 1
    if dark and 11 <= s["hour"] <= 14:
        w.append("It is dark in the middle of the day in this scenario. Check the lighting or time.")
    return w


def honest_proba(bundle, p_raw):
    priors = np.asarray(bundle["class_priors"])
    p = np.asarray(p_raw) * priors
    return p / p.sum(axis=-1, keepdims=True)


def predict(bundle, X):
    p_raw = bundle["model"].predict_proba(X)[0]
    p = honest_proba(bundle, p_raw)
    rule_class = int((p_raw * np.asarray(bundle["decision_weights"])).argmax())
    priors = np.asarray(bundle["class_priors"])
    return {
        "proba": p,                                  # honest probabilities: Slight, Serious, Fatal
        "fatal_x_avg": p[2] / priors[2],
        "ksi": p[1] + p[2],
        "ksi_x_avg": (p[1] + p[2]) / (priors[1] + priors[2]),
        "rule_class": bundle["labels"][rule_class],  # the class the tuned decision rule picks
    }


def shap_for(explainer, X, class_idx):
    """SHAP contribution of every feature towards one class, for a single row."""
    s = explainer.shap_values(X, check_additivity=False)
    s = np.stack(s, axis=-1)[0] if isinstance(s, list) else np.asarray(s)[0]
    return pd.Series(s[:, class_idx], index=X.columns)


def describe(feature, value, labels):
    """Readable 'name = value' text for a feature, using feature_labels.json."""
    name = labels["names"].get(feature, feature)
    codes = labels["codes"].get(feature)
    if value is None or (isinstance(value, float) and np.isnan(value)) or value == -1:
        return f"{name}: none (not at a junction)" if feature == "junction_control" else f"{name}: not recorded"
    if feature.startswith("veh_") or feature.startswith("is_") or feature in (
            "young_driver", "older_driver", "single_vehicle", "pedestrian_involved"):
        return f"{name}: {'yes' if value else 'no'}"
    if isinstance(codes, dict):
        return f"{name}: {codes.get(str(int(value)), f'code {int(value)}')}"
    if feature == "speed_limit":
        return f"{name.replace(' (mph)', '')}: {int(value)} mph"
    if feature == "hour":
        return f"{name}: {int(value):02d}:00"
    return f"{name}: {int(value) if float(value).is_integer() else value}"
