# ===== db.py: THE DATABASE (SQLite) =====
# Users, saved journeys, saved scenarios and alerts. Every query uses ? placeholders (protects against SQL injection).
"""The website's database: users, saved journeys, saved scenarios and notifications.

SQLite stores everything in one file (app.db) and is built into Python, so nothing extra is installed.
Passwords are never stored: only a salted PBKDF2 hash, so even someone with the file can't read them."""
from datetime import datetime
import hashlib
import json
import os
import secrets
import sqlite3

from core import ROOT

# The database is one file: app.db
DB_PATH = ROOT / "app.db"


# Open a connection; rows behave like dictionaries; foreign keys switched on
def connect():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row            # rows behave like dictionaries
    con.execute("PRAGMA foreign_keys = ON")
    return con


# Create the tables if they don't exist yet, and set up the two demo accounts.
# Their passwords come from private settings (Streamlit secrets or environment variables), never from the code.
def init_db(admin_password=None, demo_password=None):
    """Create the tables if they don't exist and set up the demo accounts.

    admin_password / demo_password: from the host's private settings. If one is given, that account's password is
    set to it (so changing the setting changes the password). If none is given, the account gets a random password
    nobody knows, so a copy of the code never comes with a working login."""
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
        CREATE TABLE IF NOT EXISTS hazards (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            category TEXT NOT NULL,
            description TEXT NOT NULL,
            town TEXT NOT NULL,
            location_detail TEXT,
            lat REAL, lon REAL,
            danger TEXT NOT NULL DEFAULT 'Medium' CHECK (danger IN ('Low', 'Medium', 'High')),
            status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected', 'resolved')),
            admin_note TEXT,
            reviewed_by INTEGER,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """)
        admin_password = admin_password or os.environ.get("ADMIN_PASSWORD")
        demo_password = demo_password or os.environ.get("DEMO_PASSWORD")
        for username, name, password, role, town in (("admin", "Site administrator", admin_password, "admin", None),
                                                     ("demo", "Demo user", demo_password, "user", "London")):
            exists = con.execute("SELECT id FROM users WHERE username = ?", (username,)).fetchone()
            if not exists:
                create_user(username, name, password or secrets.token_urlsafe(16), role=role, con=con, home_town=town)
            elif password:                                   # keep the account's password in line with the setting
                digest, salt = hash_password(password)
                con.execute("UPDATE users SET password_hash = ?, salt = ? WHERE id = ?", (digest, salt, exists["id"]))


# Current date and time as text (stored with each row)
def now():
    return datetime.now().isoformat(timespec="seconds")


# ---------- passwords ----------
# PASSWORDS: random 16-byte salt + PBKDF2-HMAC-SHA256, 200,000 rounds. Only the hash is stored, never the password
def hash_password(password, salt=None):
    """PBKDF2-HMAC-SHA256 with a random 16-byte salt and 200,000 rounds."""
    salt = salt or os.urandom(16).hex()
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 200_000).hex()
    return digest, salt


# Check a new password follows the rules (at least 8 characters, a number and a letter)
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
# Create a new user (password is hashed first)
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


# Is this username already used?
def username_taken(username):
    with connect() as con:
        return con.execute("SELECT 1 FROM users WHERE username = ?", (username.strip().lower(),)).fetchone() is not None


# LOGIN: hash the typed password with the stored salt and compare with the stored hash
def check_login(username, password):
    """Return the user as a dict if the password is right, otherwise None."""
    with connect() as con:
        row = con.execute("SELECT * FROM users WHERE username = ?", (username.strip().lower(),)).fetchone()
    if row and hash_password(password, row["salt"])[0] == row["password_hash"]:
        return public(row)
    return None


# A copy of the user without the password fields, safe to keep in the session
def public(row):
    """A user without the password fields, safe to keep in the session."""
    d = dict(row)
    d.pop("password_hash", None)
    d.pop("salt", None)
    return d


# ----- account functions: get, update profile, change password -----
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


# ----- admin functions: list users, change role, delete user, count admins -----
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
# ----- saved journeys -----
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


# ----- saved scenarios -----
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
# ALERTS: for saved journeys in the next 7 days, add a notification if they look busier or riskier than usual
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


# List alerts, and mark them all as read
def list_notifications(user_id, unread_only=False):
    sql = "SELECT * FROM notifications WHERE user_id = ?" + (" AND is_read = 0" if unread_only else "") + " ORDER BY created_at DESC"
    with connect() as con:
        return [dict(r) for r in con.execute(sql, (user_id,)).fetchall()]


def mark_all_read(user_id):
    with connect() as con:
        con.execute("UPDATE notifications SET is_read = 1 WHERE user_id = ?", (user_id,))


# Totals for the admin panel (users, admins, saved items, alerts)
def stats():
    with connect() as con:
        q = lambda sql: con.execute(sql).fetchone()[0]
        return {"users": q("SELECT COUNT(*) FROM users"), "admins": q("SELECT COUNT(*) FROM users WHERE role = 'admin'"),
                "journeys": q("SELECT COUNT(*) FROM saved_journeys"), "scenarios": q("SELECT COUNT(*) FROM saved_scenarios"),
                "notifications": q("SELECT COUNT(*) FROM notifications"),
                "hazards_pending": q("SELECT COUNT(*) FROM hazards WHERE status = 'pending'"),
                "hazards_live": q("SELECT COUNT(*) FROM hazards WHERE status = 'approved'")}


# ----- hazard reports: users report road hazards, administrators review them -----
# Types of hazard a user can report, and how dangerous they think it is
HAZARD_TYPES = ["Pothole or damaged road", "Broken or missing street lights", "Dangerous junction",
                "Speeding traffic", "Poor visibility (trees, hedges, signs)", "Flooding or ice",
                "Unsafe crossing for pedestrians", "Missing or damaged road signs", "Other"]
DANGER_LEVELS = ["Low", "Medium", "High"]
STATUS_WORDS = {"pending": "Waiting for review", "approved": "Approved: shown on the map",
                "rejected": "Not approved", "resolved": "Fixed or no longer a problem"}


# Check a report before saving it; returns a list of problems (empty = fine)
def hazard_problems(category, description, town):
    problems = []
    if category not in HAZARD_TYPES:
        problems.append("choose a type of hazard")
    if len((description or "").strip()) < 10:
        problems.append("describe the hazard in at least 10 characters")
    if not (town or "").strip():
        problems.append("give the town, city or postcode")
    return problems


# Save a new report from a user; it starts as 'pending' until an administrator reviews it
def create_hazard(user_id, category, description, town, location_detail=None, lat=None, lon=None, danger="Medium"):
    problems = hazard_problems(category, description, town)
    if problems or danger not in DANGER_LEVELS:
        raise ValueError("; ".join(problems) or "choose a danger level")
    with connect() as con:
        cur = con.execute("""INSERT INTO hazards (user_id, category, description, town, location_detail, lat, lon, danger,
                             created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                          (user_id, category, description.strip(), town.strip(), (location_detail or "").strip() or None,
                           lat, lon, danger, now(), now()))
        return cur.lastrowid


# List reports, newest first; optionally only one status, or only one user's reports (with the reporter's name)
def list_hazards(status=None, user_id=None):
    sql = ("SELECT h.*, u.username AS reporter FROM hazards h JOIN users u ON u.id = h.user_id WHERE 1 = 1"
           + (" AND h.status = ?" if status else "") + (" AND h.user_id = ?" if user_id else "") + " ORDER BY h.id DESC")
    args = [a for a in (status, user_id) if a]
    with connect() as con:
        return [dict(r) for r in con.execute(sql, args).fetchall()]


def get_hazard(hazard_id):
    with connect() as con:
        r = con.execute("SELECT * FROM hazards WHERE id = ?", (hazard_id,)).fetchone()
        return dict(r) if r else None


# ADMIN REVIEW: approve, reject or mark resolved, with an optional note; the reporter gets an alert about it
def review_hazard(hazard_id, status, admin_id, note=None):
    if status not in ("approved", "rejected", "resolved"):
        raise ValueError("status must be approved, rejected or resolved")
    h = get_hazard(hazard_id)
    if h is None:
        raise ValueError("no such report")
    with connect() as con:
        con.execute("UPDATE hazards SET status = ?, admin_note = ?, reviewed_by = ?, updated_at = ? WHERE id = ?",
                    (status, (note or "").strip() or None, admin_id, now(), hazard_id))
        words = {"approved": "was approved and is now shown on the Road Hazards map",
                 "rejected": "was not approved", "resolved": "has been marked as fixed"}[status]
        msg = f"Your hazard report \"{h['category']}\" in {h['town']} {words}." + (f" Note: {note.strip()}" if note and note.strip() else "")
        con.execute("INSERT INTO notifications (user_id, message, level, created_at) VALUES (?, ?, ?, ?)",
                    (h["user_id"], msg, "success" if status != "rejected" else "info", now()))


# A user can withdraw their own report while it is still waiting for review
def withdraw_hazard(user_id, hazard_id):
    with connect() as con:
        cur = con.execute("DELETE FROM hazards WHERE id = ? AND user_id = ? AND status = 'pending'", (hazard_id, user_id))
        return cur.rowcount == 1
