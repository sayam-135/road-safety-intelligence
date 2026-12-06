# ===== core.py: THE PREDICTION BRAIN (shared by Scenario Lab, Journey Risk and the PDF reports) =====
# No Streamlit code here, so it can be tested on its own with pytest.
"""Shared logic for the website: loading the model and data files, turning a scenario into model
features, predicting with honest probabilities, and SHAP explanations."""
from datetime import date
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

# Where the project folders are: models/ (saved models) and app_data/ (small summary files)
ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
APP_DATA = ROOT / "app_data"

# England and Wales bank holidays (gov.uk/bank-holidays), including future years for scenarios.
# "(substitute)" means the holiday fell on a weekend, so the day off moved to the next weekday.
# Bank holidays with their names, so dates can be recognised as holidays
BANK_HOLIDAY_NAMES = {date.fromisoformat(d): name for d, name in [
    ("2021-01-01", "New Year's Day"), ("2021-04-02", "Good Friday"), ("2021-04-05", "Easter Monday"),
    ("2021-05-03", "Early May bank holiday"), ("2021-05-31", "Spring bank holiday"), ("2021-08-30", "Summer bank holiday"),
    ("2021-12-27", "Christmas Day (substitute)"), ("2021-12-28", "Boxing Day (substitute)"),
    ("2022-01-03", "New Year's Day (substitute)"), ("2022-04-15", "Good Friday"), ("2022-04-18", "Easter Monday"),
    ("2022-05-02", "Early May bank holiday"), ("2022-06-02", "Spring bank holiday"), ("2022-06-03", "Platinum Jubilee bank holiday"),
    ("2022-08-29", "Summer bank holiday"), ("2022-09-19", "State Funeral of Queen Elizabeth II"),
    ("2022-12-26", "Boxing Day"), ("2022-12-27", "Christmas Day (substitute)"),
    ("2023-01-02", "New Year's Day (substitute)"), ("2023-04-07", "Good Friday"), ("2023-04-10", "Easter Monday"),
    ("2023-05-01", "Early May bank holiday"), ("2023-05-08", "Coronation of King Charles III"), ("2023-05-29", "Spring bank holiday"),
    ("2023-08-28", "Summer bank holiday"), ("2023-12-25", "Christmas Day"), ("2023-12-26", "Boxing Day"),
    ("2024-01-01", "New Year's Day"), ("2024-03-29", "Good Friday"), ("2024-04-01", "Easter Monday"),
    ("2024-05-06", "Early May bank holiday"), ("2024-05-27", "Spring bank holiday"), ("2024-08-26", "Summer bank holiday"),
    ("2024-12-25", "Christmas Day"), ("2024-12-26", "Boxing Day"),
    ("2025-01-01", "New Year's Day"), ("2025-04-18", "Good Friday"), ("2025-04-21", "Easter Monday"),
    ("2025-05-05", "Early May bank holiday"), ("2025-05-26", "Spring bank holiday"), ("2025-08-25", "Summer bank holiday"),
    ("2025-12-25", "Christmas Day"), ("2025-12-26", "Boxing Day"),
    ("2026-01-01", "New Year's Day"), ("2026-04-03", "Good Friday"), ("2026-04-06", "Easter Monday"),
    ("2026-05-04", "Early May bank holiday"), ("2026-05-25", "Spring bank holiday"), ("2026-08-31", "Summer bank holiday"),
    ("2026-12-25", "Christmas Day"), ("2026-12-28", "Boxing Day (substitute)"),
    ("2027-01-01", "New Year's Day"), ("2027-03-26", "Good Friday"), ("2027-03-29", "Easter Monday"),
    ("2027-05-03", "Early May bank holiday"), ("2027-05-31", "Spring bank holiday"), ("2027-08-30", "Summer bank holiday"),
    ("2027-12-27", "Christmas Day (substitute)"), ("2027-12-28", "Boxing Day (substitute)"),
]}
BANK_HOLIDAYS = set(BANK_HOLIDAY_NAMES)


# Turn a date into everyday words, e.g. 'Christmas Day (bank holiday)' or 'Saturday'
def day_name(day: date) -> str:
    """Everyday description of a date, e.g. 'Christmas Day (bank holiday)' or 'Saturday'."""
    name = BANK_HOLIDAY_NAMES.get(day)
    if name and name.endswith("(substitute)"):
        return name.replace(" (substitute)", " bank holiday")
    if name:
        return name if "bank holiday" in name else f"{name} (bank holiday)"
    weekday = day.strftime("%A")
    if (day.month, day.day) == (12, 25):
        return f"Christmas Day ({weekday})"           # e.g. 2027, when the day off moves to the Monday
    if (day.month, day.day) == (12, 26):
        return f"Boxing Day ({weekday})"
    return weekday


# The next bank holiday from today (used as the example date on Journey Risk)
def next_bank_holiday(today: date) -> date:
    """The next bank holiday from today, used as the example date on Journey Risk."""
    return min((d for d in BANK_HOLIDAYS if d >= today), default=today)


# Load the saved severity model bundle (model + feature list + settings) from models/
def load_bundle(models_dir=MODELS):
    return joblib.load(models_dir / "severity_model.joblib")


# Load one small JSON file from app_data/
def load_json(name, folder=APP_DATA):
    return json.loads((folder / name).read_text(encoding="utf-8"))


# Give junction codes readable names, so explanations say 'Crossroads' not 'code 16'
def readable_labels(labels, presets):
    """Add junction names from the presets, so explanations say 'Crossroads' instead of 'code 16'."""
    out = {"names": dict(labels["names"]), "codes": dict(labels["codes"])}
    out["codes"]["second_road_class"] = dict(out["codes"].get("second_road_class", {}), **{"0": "none (not at a junction)"})
    out["codes"]["junction_detail"] = {str(int(v["junction_detail"])): k for k, v in presets["junction_presets"].items()
                                       if k != "Roundabout" and v.get("junction_detail") is not None}
    return out


# Date and hour -> calendar inputs the model expects (day of week, month, weekend, bank holiday)
def calendar_features(day: date, hour: int) -> dict:
    """STATS19 codes day_of_week as 1 = Sunday ... 7 = Saturday."""
    stats19_dow = (day.isoweekday() % 7) + 1
    return {
        "day_of_week": stats19_dow, "hour": hour, "month": day.month,
        "is_weekend": int(stats19_dow in (1, 7)),
        "is_bank_holiday": int(day in BANK_HOLIDAYS),
        "is_christmas_day": int(day.month == 12 and day.day == 25),
    }


# MAIN STEP 1: turn the user's form answers into exactly one row of model inputs, in the right order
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


# Warnings for combinations that don't make sense (e.g. a bicycle on a motorway)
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


# MAIN STEP 2: correct the probabilities. Training gave rare classes extra weight, so multiply by the
# real share of each class (slight/serious/fatal) and rescale to add up to 1 -> real-world chances
def honest_proba(bundle, p_raw):
    priors = np.asarray(bundle["class_priors"])
    p = np.asarray(p_raw) * priors
    return p / p.sum(axis=-1, keepdims=True)


# MAIN STEP 3: predict. Returns the honest probabilities plus 'times the average' figures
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


# MAIN STEP 4: SHAP - how much each input pushed the prediction up or down for one class
def shap_for(explainer, X, class_idx):
    """SHAP contribution of every feature towards one class, for a single row."""
    s = explainer.shap_values(X, check_additivity=False)
    s = np.stack(s, axis=-1)[0] if isinstance(s, list) else np.asarray(s)[0]
    return pd.Series(s[:, class_idx], index=X.columns)


# Turn one input and its value into readable text, e.g. 'Lighting: Darkness, no street lights'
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
