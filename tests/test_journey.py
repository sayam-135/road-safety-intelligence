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


def test_best_time_to_leave_finds_night_more_serious(forecast, bundle, presets, fake_route):
    """On the same route, leaving late on a winter evening (all in the dark) gives a higher fatal share than midday."""
    from datetime import date
    rows = J.compare_departures(forecast, bundle, presets, fake_route, date(2026, 12, 8), [12, 22], 1, 1, "veh_car")
    noon, night = rows
    assert noon["dark_share"] == 0 and night["dark_share"] == 1
    assert night["fatal"] > noon["fatal"]
    assert all(0 < r["fatal"] < r["ksi"] < 1 for r in rows)


def test_hazards_near_route(fake_route):
    hazards = [{"id": 1, "lat": 51.7, "lon": -0.14},          # about 1 km from the route
               {"id": 2, "lat": 51.7, "lon": -0.30},          # about 12 km away
               {"id": 3, "lat": None, "lon": None}]           # no location
    near = J.hazards_near_route(fake_route, hazards)
    assert [h["id"] for h in near] == [1] and near[0]["km_from_route"] <= 2


# ---------- weather from the forecast ----------
@pytest.mark.parametrize("code, rain, temp, wind, recent, expected", [
    (0, 0.0, 12, 10, 0.0, ("Fine", "Dry")),
    (3, 0.0, 12, 60, 0.0, ("Fine, high winds", "Dry")),
    (61, 1.2, 9, 20, 0.0, ("Rain", "Wet or damp")),
    (63, 3.0, 9, 55, 2.0, ("Rain, high winds", "Wet or damp")),
    (45, 0.0, 4, 5, 0.0, ("Fog or mist", "Dry")),
    (73, 0.4, -1, 10, 0.0, ("Snow", "Snow")),
    (1, 0.0, 0.0, 5, 1.0, ("Fine", "Frost or ice")),            # dry now, but it rained and it is freezing
    (0, 0.0, -3, 5, 0.0, ("Fine", "Frost or ice")),
])
def test_forecast_hour_becomes_stats19_weather(code, rain, temp, wind, recent, expected):
    assert J.weather_to_stats19(code, rain, temp, wind, recent) == expected


def _fake_forecast(n_places, day, rainy_place=0):
    """What the weather service would send back: one hourly series per place, rain at one place only."""
    times = [f"{day}T{h:02d}:00" for h in range(24)]
    out = []
    for k in range(n_places):
        rain = [2.0 if k == rainy_place else 0.0] * 24
        out.append({"hourly": {"time": times, "weather_code": [61 if k == rainy_place else 1] * 24, "precipitation": rain,
                               "temperature_2m": [8.0] * 24, "wind_speed_10m": [15.0] * 24}})
    return out


def test_each_section_gets_its_own_weather(monkeypatch, fake_route):
    from datetime import date
    day = date(2026, 12, 8)
    secs = J.split_sections(fake_route, datetime(2026, 12, 8, 9, 0))
    monkeypatch.setattr(J, "_get", lambda url, params: _fake_forecast(len(params["latitude"].split(",")), day))
    series = J.fetch_route_weather(secs, today=day)
    assert J.apply_route_weather(secs, series) == len(secs)
    assert (secs[0]["weather"], secs[0]["surface"]) == ("Rain", "Wet or damp")
    assert all((s["weather"], s["surface"]) == ("Fine", "Dry") for s in secs[1:])


def test_no_forecast_for_dates_too_far_ahead(monkeypatch, fake_route):
    from datetime import date
    monkeypatch.setattr(J, "_get", lambda *a: (_ for _ in ()).throw(AssertionError("should not ask")))
    secs = J.split_sections(fake_route, datetime(2027, 6, 1, 9, 0))
    assert J.fetch_route_weather(secs, today=date(2026, 12, 8)) is None


def test_service_failure_gives_no_forecast(monkeypatch, fake_route):
    from datetime import date
    def down(*a):
        raise ConnectionError("no internet")
    monkeypatch.setattr(J, "_get", down)
    secs = J.split_sections(fake_route, datetime(2026, 12, 8, 9, 0))
    assert J.fetch_route_weather(secs, today=date(2026, 12, 8)) is None


def test_best_time_uses_the_forecast(forecast, bundle, presets, fake_route):
    from datetime import date
    day = date(2026, 12, 8)
    series = [h["hourly"] for h in _fake_forecast(5, day, rainy_place=2)]
    rows = J.compare_departures(forecast, bundle, presets, fake_route, day, [10, 14], 1, 1, "veh_car", weather_series=series)
    assert all(abs(r["wet_share"] - 0.2) < 1e-9 for r in rows)    # one of the five sections is wet


def test_recent_past_trip_still_gets_weather(monkeypatch, fake_route):
    from datetime import date
    day = date(2026, 12, 5)                                      # yesterday
    secs = J.split_sections(fake_route, datetime(2026, 12, 5, 12, 0))
    monkeypatch.setattr(J, "_get", lambda url, params: _fake_forecast(len(params["latitude"].split(",")), day))
    assert J.apply_route_weather(secs, J.fetch_route_weather(secs, today=date(2026, 12, 6))) == len(secs)
    assert J.weather_date_status(date(2026, 1, 1), date(2026, 12, 6)) == "too long ago"
    assert J.weather_date_status(date(2027, 1, 30), date(2026, 12, 6)) == "too far ahead"
