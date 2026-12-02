"""Tests for journey.py: distances, road types, splitting a route and the collision forecast. No internet needed."""
from datetime import datetime

import joblib
import pytest

import core
import journey as J


def test_distance_london_to_manchester():
    km = J.km_between(J.TOWNS["london"], J.TOWNS["manchester"])
    assert 255 < km < 270                                       # about 262 km in a straight line


@pytest.mark.parametrize("ref, label, limit", [("M6", "Motorway", 70), ("A41", "A road", 60), ("B1234", "B road", 60),
                                               ("", "Local road", 30), ("A1(M)", "Motorway", 70)])
def test_road_class_assumptions(ref, label, limit):
    r = J.road_class(ref)
    assert r["label"] == label and r["speed_limit"] == limit


def test_big_towns_are_found_without_internet(monkeypatch):
    def no_internet(*args, **kwargs):
        raise AssertionError("tried to use the internet")
    monkeypatch.setattr(J, "_get", no_internet)
    lat, lon, name = J.geocode("  manchester ")
    assert name == "Manchester" and 53 < lat < 54


@pytest.fixture
def fake_route():
    """A made-up 100 km route going north from London on the M1, taking 1 hour."""
    coords = [(51.5 + i * 0.009, -0.13) for i in range(101)]   # about 1 km per point
    return {"coords": coords, "distance_km": 100, "duration_h": 1.0, "steps": [{"distance": 100_000, "ref": "M1", "name": ""}]}


def test_route_is_split_into_timed_sections(fake_route):
    depart = datetime(2026, 12, 26, 9, 0)
    sections = J.split_sections(fake_route, depart)
    assert len(sections) == 5                                   # 100 km in 20 km pieces
    times = [s["time"] for s in sections]
    assert times == sorted(times)                               # reached one after another
    assert depart < times[0] and times[-1] < datetime(2026, 12, 26, 10, 0)
    assert all(s["label"] == "Motorway" and "M1 motorway" in s["place"] for s in sections)


def test_darkness_by_month_and_hour():
    assert J.is_dark(datetime(2026, 12, 20, 23, 0))
    assert not J.is_dark(datetime(2026, 6, 20, 13, 0))


def test_night_section_on_rural_road_is_dark_and_unlit():
    s = dict(time=datetime(2026, 12, 20, 23, 0), **J.road_class("A41"))      # A roads are assumed rural
    sc = J.section_scenario(s, weather_code=2, surface_code=2, my_vehicle="veh_motorcycle")
    assert sc["light_conditions"] == 6                          # dark, no street lighting
    assert sc["vehicles"] == ["veh_car", "veh_motorcycle"]


@pytest.fixture(scope="module")
def forecast():
    return J.prepare_forecast_bundle(joblib.load(core.MODELS / "forecast_model.joblib"))


def test_bank_holiday_forecasts_fewer_collisions(forecast):
    """The forecast model learned that bank holidays are quieter than normal weekdays."""
    london = J.TOWNS["london"]
    holiday = J.forecast_sections(forecast, [{"mid": london, "time": datetime(2026, 8, 31, 9, 0)}])[0]   # bank holiday Monday
    monday = J.forecast_sections(forecast, [{"mid": london, "time": datetime(2026, 8, 24, 9, 0)}])[0]
    assert holiday["expected"] < monday["expected"]
    assert holiday["ratio"] < 1


def test_outside_britain_gives_no_data(forecast):
    s = J.forecast_sections(forecast, [{"mid": (48.85, 2.35), "time": datetime(2026, 8, 24, 9, 0)}])[0]   # Paris
    assert s["level"] == "No data" and s["expected"] is None


def test_northern_ireland_is_recognised_as_not_covered():
    assert J.in_northern_ireland(54.597, -5.930)                # Belfast
    assert J.in_northern_ireland(54.997, -7.309)                # Derry/Londonderry
    assert not J.in_northern_ireland(55.29, -5.80)              # Mull of Kintyre, Scotland
    assert not J.in_northern_ireland(54.90, -5.03)              # Stranraer, Scotland
    assert not J.in_northern_ireland(*J.TOWNS["london"])
