"""Tests for db.py: accounts, passwords, saved journeys and alerts. Each test uses its own empty database."""
import sqlite3
from datetime import date, timedelta

import pytest
from conftest import ADMIN_PW, DEMO_PW


def test_demo_accounts_are_created(temp_db):
    assert temp_db.check_login("admin", ADMIN_PW)["role"] == "admin"
    assert temp_db.check_login("demo", DEMO_PW)["role"] == "user"


def test_login_fails_with_wrong_password(temp_db):
    assert temp_db.check_login("demo", "wrong-password") is None
    assert temp_db.check_login("nobody", DEMO_PW) is None


def test_password_is_never_stored(temp_db):
    temp_db.create_user("sam", "Sam", "Secret123")
    with temp_db.connect() as con:
        row = dict(con.execute("SELECT * FROM users WHERE username = 'sam'").fetchone())
    assert "Secret123" not in str(row.values())
    assert len(row["password_hash"]) == 64                     # SHA-256 written as 64 hex characters
    assert "password_hash" not in temp_db.check_login("sam", "Secret123")   # never sent to the page


def test_same_password_gives_different_hashes(temp_db):
    """A random salt means two users with the same password have different hashes."""
    assert temp_db.hash_password("Secret123")[0] != temp_db.hash_password("Secret123")[0]


def test_password_rules(temp_db):
    assert len(temp_db.password_problems("abc")) == 2          # too short, no number
    assert temp_db.password_problems("Strong123") == []


def test_usernames_are_unique_ignoring_capitals(temp_db):
    assert temp_db.username_taken("DEMO")
    with pytest.raises(sqlite3.IntegrityError):
        temp_db.create_user("Demo", "Someone else", "Another123")


def journey(days_ahead, change=0.10):
    return {"from": "London", "to": "Manchester", "date": str(date.today() + timedelta(days=days_ahead)), "time": "09:00",
            "vehicle": "Car", "weather": "Fine", "surface": "Dry", "forecast_change": change, "worst_fatal_x": 1.0,
            "worst_road": "M6 motorway near Stoke"}


def test_users_only_see_and_delete_their_own_journeys(temp_db):
    demo = temp_db.check_login("demo", DEMO_PW)["id"]
    admin = temp_db.check_login("admin", ADMIN_PW)["id"]
    temp_db.save_journey(demo, journey(3))
    jid = temp_db.list_journeys(demo)[0]["id"]
    assert temp_db.list_journeys(admin) == []
    temp_db.delete_journey(admin, jid)                         # someone else's journey: nothing happens
    assert len(temp_db.list_journeys(demo)) == 1
    temp_db.delete_journey(demo, jid)
    assert temp_db.list_journeys(demo) == []


def test_alert_only_for_busy_journeys_in_the_next_week_and_only_once(temp_db):
    demo = temp_db.check_login("demo", DEMO_PW)["id"]
    temp_db.save_journey(demo, journey(3, change=0.10))        # busier than usual, in 3 days: alert
    temp_db.save_journey(demo, journey(3, change=-0.10))       # quieter than usual: no alert
    temp_db.save_journey(demo, journey(30, change=0.10))       # a month away: no alert yet
    assert temp_db.create_alerts_for_upcoming(demo, date.today()) == 1
    assert temp_db.create_alerts_for_upcoming(demo, date.today()) == 0     # not repeated
    assert len(temp_db.list_notifications(demo, unread_only=True)) == 1
    temp_db.mark_all_read(demo)
    assert temp_db.list_notifications(demo, unread_only=True) == []


def test_deleting_a_user_deletes_their_saved_items(temp_db):
    temp_db.create_user("sam", "Sam", "Secret123")
    sam = temp_db.check_login("sam", "Secret123")["id"]
    temp_db.save_journey(sam, journey(3))
    temp_db.delete_user(sam)
    assert temp_db.list_journeys(sam) == []
    assert temp_db.get_user(sam) is None


# ---------- hazard reports ----------
def _reporter(temp_db):
    return temp_db.check_login("demo", DEMO_PW)["id"], temp_db.check_login("admin", ADMIN_PW)["id"]


def test_new_hazard_waits_for_review(temp_db):
    user, _ = _reporter(temp_db)
    hid = temp_db.create_hazard(user, "Pothole or damaged road", "Deep pothole in the left lane", "Leeds", "A61", 53.8, -1.55, "High")
    assert temp_db.get_hazard(hid)["status"] == "pending"
    assert temp_db.list_hazards(status="approved") == []           # not on the public map yet
    assert temp_db.stats()["hazards_pending"] == 1


def test_bad_hazard_reports_are_refused(temp_db):
    user, _ = _reporter(temp_db)
    assert temp_db.hazard_problems("Not a type", "short", "") == [
        "choose a type of hazard", "describe the hazard in at least 10 characters", "give the town, city or postcode"]
    with pytest.raises(ValueError):
        temp_db.create_hazard(user, "Other", "too short", "Leeds")


def test_approving_a_hazard_shows_it_and_alerts_the_reporter(temp_db):
    user, admin = _reporter(temp_db)
    hid = temp_db.create_hazard(user, "Flooding or ice", "Road floods after heavy rain", "York", lat=53.96, lon=-1.08)
    temp_db.review_hazard(hid, "approved", admin, "Thanks, passed to the council")
    assert [h["id"] for h in temp_db.list_hazards(status="approved")] == [hid]
    alerts = temp_db.list_notifications(user, unread_only=True)
    assert len(alerts) == 1 and "approved" in alerts[0]["message"] and "council" in alerts[0]["message"]
    temp_db.review_hazard(hid, "resolved", admin)
    assert temp_db.get_hazard(hid)["status"] == "resolved"


def test_only_pending_reports_can_be_withdrawn_by_their_owner(temp_db):
    user, admin = _reporter(temp_db)
    hid = temp_db.create_hazard(user, "Speeding traffic", "Cars speed past the school gates", "Bath")
    assert not temp_db.withdraw_hazard(admin, hid)                  # someone else's report
    temp_db.review_hazard(hid, "approved", admin)
    assert not temp_db.withdraw_hazard(user, hid)                   # already reviewed
    hid2 = temp_db.create_hazard(user, "Other", "Fallen tree branch over the lane", "Bath")
    assert temp_db.withdraw_hazard(user, hid2) and temp_db.get_hazard(hid2) is None


def test_deleting_a_user_deletes_their_hazard_reports(temp_db):
    temp_db.create_user("kim", "Kim", "Secret123")
    kim = temp_db.check_login("kim", "Secret123")["id"]
    temp_db.create_hazard(kim, "Other", "Broken barrier on the bend", "Hull")
    temp_db.delete_user(kim)
    assert temp_db.list_hazards() == []



def test_demo_passwords_come_from_settings_not_the_code(tmp_path, monkeypatch):
    import db
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "secret.db")
    monkeypatch.delenv("ADMIN_PASSWORD", raising=False)
    db.init_db()                                             # no setting: nobody can log in as admin
    assert db.check_login("admin", "Admin@2026") is None
    db.init_db(admin_password="NewSecret9")                  # setting the password later updates the account
    assert db.check_login("admin", "NewSecret9")["role"] == "admin"
