"""Shared set-up for the tests. pytest runs this file automatically before the tests."""
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))   # so the tests can import the website's files
import core  # noqa: E402
import db  # noqa: E402

# Passwords used only inside the temporary test database
ADMIN_PW, DEMO_PW = "TestAdmin1", "TestDemo1"


@pytest.fixture(scope="session")
def bundle():
    """The real trained severity model, loaded once for all tests."""
    return core.load_bundle()


@pytest.fixture(scope="session")
def presets():
    return core.load_json("scenario_presets.json")


@pytest.fixture
def scenario():
    """An ordinary scenario: car hits car on a 30 mph town road, in daylight, on a dry Tuesday afternoon."""
    return dict(first_road_class=3, road_type=6, speed_limit=30, urban_or_rural_area=1, junction="Not at a junction",
                light_conditions=1, weather_conditions=1, road_surface_conditions=1, day=date(2026, 3, 10), hour=14,
                vehicles=["veh_car"], pedestrian_involved=False, number_of_vehicles=2, young_driver=False,
                older_driver=False)


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    """A fresh, empty database in a temporary folder, so tests never touch the real app.db."""
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    db.init_db(admin_password=ADMIN_PW, demo_password=DEMO_PW)
    return db
