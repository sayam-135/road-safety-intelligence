"""Tests for core.py: turning a scenario into model inputs, and the predictions."""
from datetime import date

import numpy as np

import core


def test_sunday_is_day_1_like_stats19():
    f = core.calendar_features(date(2026, 11, 29), 10)        # 29 Nov 2026 is a Sunday
    assert f["day_of_week"] == 1
    assert f["is_weekend"] == 1


def test_bank_holidays_and_christmas():
    assert core.calendar_features(date(2026, 12, 25), 12)["is_christmas_day"] == 1
    assert core.calendar_features(date(2026, 12, 28), 12)["is_bank_holiday"] == 1     # Boxing Day (substitute)
    assert core.calendar_features(date(2026, 12, 29), 12)["is_bank_holiday"] == 0


def test_row_has_every_model_input_in_the_right_order(bundle, presets, scenario):
    X = core.build_row(scenario, presets, bundle)
    assert X.shape == (1, len(bundle["features"]))
    assert list(X.columns) == bundle["features"]
    assert not X.isna().any().any()


def test_motorway_is_marked_as_trunk_road(bundle, presets, scenario):
    X = core.build_row(dict(scenario, first_road_class=1, speed_limit=70), presets, bundle)
    assert X["trunk_road_flag"].iloc[0] == 1


def test_one_vehicle_means_single_vehicle_collision(bundle, presets, scenario):
    X = core.build_row(dict(scenario, number_of_vehicles=1), presets, bundle)
    assert X["single_vehicle"].iloc[0] == 1


def test_warnings_for_impossible_scenarios(scenario):
    assert core.check_scenario(scenario) == []
    odd = dict(scenario, first_road_class=1, speed_limit=30, vehicles=["veh_car", "veh_pedal_cycle"])
    assert len(core.check_scenario(odd)) == 2                  # slow motorway + bicycle on a motorway


def test_probabilities_add_up_to_one(bundle, presets, scenario):
    r = core.predict(bundle, core.build_row(scenario, presets, bundle))
    assert np.isclose(r["proba"].sum(), 1)
    assert (r["proba"] >= 0).all() and (r["proba"] <= 1).all()
    assert np.isclose(r["ksi"], r["proba"][1] + r["proba"][2])
    assert r["rule_class"] in bundle["labels"]


def test_prior_correction_gives_real_shares_for_a_neutral_score(bundle):
    """If the model scores all three classes equally, the corrected probabilities equal the real class shares."""
    p = core.honest_proba(bundle, [1 / 3, 1 / 3, 1 / 3])
    assert np.allclose(p, bundle["class_priors"])


def test_dangerous_scenario_scores_higher_than_ordinary_one(bundle, presets, scenario):
    """Sanity check against the data: a rural 60 mph road at night with a motorcycle should be riskier than
    a 30 mph town road in daylight."""
    risky = dict(scenario, speed_limit=60, urban_or_rural_area=2, light_conditions=6, hour=23,
                 vehicles=["veh_car", "veh_motorcycle"])
    ordinary = core.predict(bundle, core.build_row(scenario, presets, bundle))
    dangerous = core.predict(bundle, core.build_row(risky, presets, bundle))
    assert dangerous["proba"][2] > ordinary["proba"][2]
    assert dangerous["ksi"] > ordinary["ksi"]


def test_holidays_have_everyday_names():
    assert core.day_name(date(2026, 12, 25)) == "Christmas Day (bank holiday)"
    assert core.day_name(date(2026, 12, 28)) == "Boxing Day bank holiday (moved from the weekend)"
    assert core.day_name(date(2026, 8, 31)) == "Summer bank holiday"
    assert core.day_name(date(2026, 3, 10)) == "Tuesday"


def test_next_bank_holiday():
    assert core.next_bank_holiday(date(2026, 12, 2)) == date(2026, 12, 25)
    assert core.next_bank_holiday(date(2026, 12, 26)) == date(2026, 12, 28)
