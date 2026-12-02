"""The website's database: users, saved journeys, saved scenarios and notifications.

SQLite stores everything in one file (app.db) and is built into Python, so nothing extra is installed.
Passwords are never stored: only a salted PBKDF2 hash, so even someone with the file can't read them."""
from datetime import datetime
import hashlib
import json
import os
import sqlite3

from core import ROOT

DB_PATH = ROOT / "app.db"


def connect():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row            # rows behave like dictionaries
    con.execute("PRAGMA foreign_keys = ON")
    return con


def init_db():
    """Create the tables if they don't exist, and add two demo accounts the first time."""
    with connect() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            email TEXT,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),
            home_town TEXT,
            default_vehicle TEXT DEFAULT 'Car',
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS saved_journeys (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            from_place TEXT NOT NULL, to_place TEXT NOT NULL,
            travel_date TEXT NOT NULL, travel_time TEXT NOT NULL,
            vehicle TEXT, weather TEXT, surface TEXT,
            forecast_change REAL,             -- e.g. -0.07 = 7% fewer collisions than a normal weekday
            worst_fatal_x REAL,               -- highest 'times the average' fatal risk on the route
            worst_road TEXT,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS saved_scenarios (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            name TEXT NOT NULL,
            scenario_json TEXT NOT NULL,
            fatal_prob REAL, ksi_prob REAL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS notifications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            message TEXT NOT NULL,
            level TEXT NOT NULL DEFAULT 'info',
            journey_id INTEGER,
            is_read INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );
        """)
        if con.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0:
            create_user("admin", "Site administrator", "Admin@2026", role="admin", con=con)
            create_user("demo", "Demo user", "Demo@2026", con=con, home_town="London")


def now():
    return datetime.now().isoformat(timespec="seconds")


# ---------- passwords ----------
def hash_password(password, salt=None):
    """PBKDF2-HMAC-SHA256 with a random 16-byte salt and 200,000 rounds."""
    salt = salt or os.urandom(16).hex()
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 200_000).hex()
    return digest, salt


def password_problems(password):
    problems = []
    if len(password) < 8:
        problems.append("at least 8 characters")
    if not any(c.isdigit() for c in password):
        problems.append("a number")
    if not any(c.isalpha() for c in password):
        problems.append("a letter")
    return problems


# ---------- users ----------
def create_user(username, name, password, email=None, role="user", home_town=None, con=None):
    digest, salt = hash_password(password)
    sql = ("INSERT INTO users (username, name, email, password_hash, salt, role, home_town, created_at) "
           "VALUES (?, ?, ?, ?, ?, ?, ?, ?)")
    args = (username.strip().lower(), name.strip(), email, digest, salt, role, home_town, now())
    if con is not None:
        con.execute(sql, args)
        return
    with connect() as c:
        c.execute(sql, args)


def username_taken(username):
    with connect() as con:
        return con.execute("SELECT 1 FROM users WHERE username = ?", (username.strip().lower(),)).fetchone() is not None


def check_login(username, password):
    """Return the user as a dict if the password is right, otherwise None."""
    with connect() as con:
        row = con.execute("SELECT * FROM users WHERE username = ?", (username.strip().lower(),)).fetchone()
    if row and hash_password(password, row["salt"])[0] == row["password_hash"]:
        return public(row)
    return None


def public(row):
    """A user without the password fields, safe to keep in the session."""
    d = dict(row)
    d.pop("password_hash", None)
    d.pop("salt", None)
    return d


def get_user(user_id):
    with connect() as con:
        row = con.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return public(row) if row else None


def update_profile(user_id, name, email, home_town, default_vehicle):
    with connect() as con:
        con.execute("UPDATE users SET name = ?, email = ?, home_town = ?, default_vehicle = ? WHERE id = ?",
                    (name.strip(), email, home_town, default_vehicle, user_id))


def change_password(user_id, new_password):
    digest, salt = hash_password(new_password)
    with connect() as con:
        con.execute("UPDATE users SET password_hash = ?, salt = ? WHERE id = ?", (digest, salt, user_id))


def list_users():
    with connect() as con:
        rows = con.execute("""
            SELECT u.id, u.username, u.name, u.email, u.role, u.created_at,
                   (SELECT COUNT(*) FROM saved_journeys j WHERE j.user_id = u.id) AS journeys,
                   (SELECT COUNT(*) FROM saved_scenarios s WHERE s.user_id = u.id) AS scenarios
            FROM users u ORDER BY u.created_at""").fetchall()
    return [dict(r) for r in rows]


def set_role(user_id, role):
    with connect() as con:
        con.execute("UPDATE users SET role = ? WHERE id = ?", (role, user_id))


def delete_user(user_id):
    with connect() as con:
        con.execute("DELETE FROM users WHERE id = ?", (user_id,))


def admin_count():
    with connect() as con:
        return con.execute("SELECT COUNT(*) FROM users WHERE role = 'admin'").fetchone()[0]


# ---------- saved journeys and scenarios ----------
def save_journey(user_id, j):
    with connect() as con:
        con.execute("""INSERT INTO saved_journeys (user_id, from_place, to_place, travel_date, travel_time, vehicle,
                       weather, surface, forecast_change, worst_fatal_x, worst_road, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (user_id, j["from"], j["to"], j["date"], j["time"], j["vehicle"], j["weather"], j["surface"],
                     j["forecast_change"], j["worst_fatal_x"], j["worst_road"], now()))


def list_journeys(user_id):
    with connect() as con:
        rows = con.execute("SELECT * FROM saved_journeys WHERE user_id = ? ORDER BY travel_date, travel_time",
                           (user_id,)).fetchall()
    return [dict(r) for r in rows]


def delete_journey(user_id, journey_id):
    with connect() as con:
        con.execute("DELETE FROM saved_journeys WHERE id = ? AND user_id = ?", (journey_id, user_id))


def save_scenario(user_id, name, scenario, fatal_prob, ksi_prob):
    s = dict(scenario, day=str(scenario["day"]))          # dates aren't JSON, so store as text
    with connect() as con:
        con.execute("INSERT INTO saved_scenarios (user_id, name, scenario_json, fatal_prob, ksi_prob, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)", (user_id, name, json.dumps(s), fatal_prob, ksi_prob, now()))


def list_scenarios(user_id):
    with connect() as con:
        rows = con.execute("SELECT * FROM saved_scenarios WHERE user_id = ? ORDER BY created_at DESC", (user_id,)).fetchall()
    return [dict(r) for r in rows]


def delete_scenario(user_id, scenario_id):
    with connect() as con:
        con.execute("DELETE FROM saved_scenarios WHERE id = ? AND user_id = ?", (scenario_id, user_id))


# ---------- notifications ----------
def create_alerts_for_upcoming(user_id, today, days_ahead=7):
    """Add one notification per saved journey in the next week that looks busier or riskier than usual.
    Uses the forecast saved with the journey, so no internet is needed. Never adds the same alert twice."""
    added = 0
    with connect() as con:
        rows = con.execute("SELECT * FROM saved_journeys WHERE user_id = ?", (user_id,)).fetchall()
        for j in rows:
            days = (datetime.fromisoformat(j["travel_date"]).date() - today).days
            if not 0 <= days <= days_ahead:
                continue
            reasons = []
            if j["forecast_change"] is not None and j["forecast_change"] >= 0.05:
                reasons.append(f"about {j['forecast_change']:.0%} more collisions than a normal weekday")
            if j["worst_fatal_x"] is not None and j["worst_fatal_x"] >= 1.5:
                reasons.append(f"crashes on {j['worst_road']} tend to be serious ({j['worst_fatal_x']:.1f}× the average fatal risk)")
            if not reasons:
                continue
            exists = con.execute("SELECT 1 FROM notifications WHERE user_id = ? AND journey_id = ?", (user_id, j["id"])).fetchone()
            if exists:
                continue
            when = "today" if days == 0 else "tomorrow" if days == 1 else f"in {days} days"
            msg = f"Your journey {j['from_place']} → {j['to_place']} is {when} ({j['travel_date']} {j['travel_time']}): " + "; ".join(reasons) + "."
            con.execute("INSERT INTO notifications (user_id, message, level, journey_id, created_at) VALUES (?, ?, 'warning', ?, ?)",
                        (user_id, msg, j["id"], now()))
            added += 1
    return added


def list_notifications(user_id, unread_only=False):
    sql = "SELECT * FROM notifications WHERE user_id = ?" + (" AND is_read = 0" if unread_only else "") + " ORDER BY created_at DESC"
    with connect() as con:
        return [dict(r) for r in con.execute(sql, (user_id,)).fetchall()]


def mark_all_read(user_id):
    with connect() as con:
        con.execute("UPDATE notifications SET is_read = 1 WHERE user_id = ?", (user_id,))


def stats():
    with connect() as con:
        q = lambda sql: con.execute(sql).fetchone()[0]
        return {"users": q("SELECT COUNT(*) FROM users"), "admins": q("SELECT COUNT(*) FROM users WHERE role = 'admin'"),
                "journeys": q("SELECT COUNT(*) FROM saved_journeys"), "scenarios": q("SELECT COUNT(*) FROM saved_scenarios"),
                "notifications": q("SELECT COUNT(*) FROM notifications")}
