"""Journey logic: find places, get the road route, split it into sections, and forecast each section.
No Streamlit code here, so it can be tested on its own."""
from datetime import datetime, timedelta
import math

import numpy as np
import pandas as pd
import requests

import core

HEADERS = {"User-Agent": "UK-Road-Safety-Intelligence/1.0 (university student project)"}   # map services ask apps to identify themselves
TIMEOUT = (6, 20)           # seconds to connect, seconds to wait for an answer
SECTION_KM = 20

# Approximate sunrise and sunset (local time, middle of England) for each month, used to decide day or dark.
SUN = {1: (8.0, 16.3), 2: (7.4, 17.2), 3: (6.4, 18.0), 4: (6.3, 19.8), 5: (5.3, 20.7), 6: (4.7, 21.4),
       7: (5.1, 21.2), 8: (5.9, 20.3), 9: (6.8, 19.2), 10: (7.6, 18.1), 11: (7.3, 16.3), 12: (8.1, 15.9)}

# Major towns and cities (approximate centre), so common journeys work without an online place search.
TOWNS = {
    "london": (51.5074, -0.1278), "birmingham": (52.4862, -1.8904), "manchester": (53.4808, -2.2426),
    "leeds": (53.8008, -1.5491), "liverpool": (53.4084, -2.9916), "sheffield": (53.3811, -1.4701),
    "bristol": (51.4545, -2.5879), "newcastle": (54.9783, -1.6178), "newcastle upon tyne": (54.9783, -1.6178),
    "nottingham": (52.9548, -1.1581), "leicester": (52.6369, -1.1398), "coventry": (52.4068, -1.5197),
    "bradford": (53.7960, -1.7594), "cardiff": (51.4816, -3.1791), "swansea": (51.6214, -3.9436),
    "edinburgh": (55.9533, -3.1883), "glasgow": (55.8642, -4.2518), "aberdeen": (57.1497, -2.0943),
    "dundee": (56.4620, -2.9707), "inverness": (57.4778, -4.2247), "cambridge": (52.2053, 0.1218),
    "oxford": (51.7520, -1.2577), "southampton": (50.9097, -1.4044), "portsmouth": (50.8198, -1.0880),
    "brighton": (50.8225, -0.1372), "plymouth": (50.3755, -4.1427), "exeter": (50.7184, -3.5339),
    "norwich": (52.6309, 1.2974), "ipswich": (52.0567, 1.1482), "york": (53.9600, -1.0873),
    "hull": (53.7676, -0.3274), "stoke-on-trent": (53.0027, -2.1794), "stoke": (53.0027, -2.1794),
    "derby": (52.9225, -1.4746), "wolverhampton": (52.5862, -2.1288), "reading": (51.4543, -0.9781),
    "milton keynes": (52.0406, -0.7594), "northampton": (52.2405, -0.9027), "peterborough": (52.5695, -0.2405),
    "luton": (51.8787, -0.4200), "gloucester": (51.8642, -2.2382), "bath": (51.3751, -2.3618),
    "lincoln": (53.2307, -0.5406), "preston": (53.7632, -2.7031), "blackpool": (53.8175, -3.0357),
    "carlisle": (54.8925, -2.9329), "sunderland": (54.9069, -1.3838), "middlesbrough": (54.5742, -1.2350),
    "dover": (51.1279, 1.3134), "canterbury": (51.2802, 1.0789), "swindon": (51.5558, -1.7797),
    "chester": (53.1934, -2.8931), "worcester": (52.1920, -2.2200), "leek": (53.1048, -2.0236),
}


def _get(url, params):
    """GET with one retry, because free map services sometimes time out."""
    for attempt in range(2):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if attempt == 1:
                raise


def geocode(place):
    """Place name -> (lat, lon, name). Built-in towns first, then OpenStreetMap's Nominatim, then Photon as a backup."""
    key = place.strip().lower()
    if key in TOWNS:
        lat, lon = TOWNS[key]
        return lat, lon, place.strip().title()
    try:
        hits = _get("https://nominatim.openstreetmap.org/search",
                    {"q": place, "format": "json", "limit": 1, "countrycodes": "gb"})
        if hits:
            return float(hits[0]["lat"]), float(hits[0]["lon"]), hits[0]["display_name"]
    except requests.RequestException:
        pass                                    # fall through to the backup service
    hits = _get("https://photon.komoot.io/api/", {"q": place, "limit": 1, "bbox": "-8.7,49.8,1.9,60.9"})
    if hits.get("features"):
        f = hits["features"][0]
        lon, lat = f["geometry"]["coordinates"]
        return lat, lon, f["properties"].get("name", place)
    return None


ROUTE_SERVERS = ["https://router.project-osrm.org/route/v1/driving",
                 "https://routing.openstreetmap.de/routed-car/route/v1/driving"]


def in_northern_ireland(lat, lon):
    """Rough box around Northern Ireland, which STATS19 doesn't cover. Scotland's Mull of Kintyre (55.3 N) stays outside it."""
    return 54.0 <= lat <= 55.25 and -8.2 <= lon <= -5.35


def get_route(a, b):
    """Driving route between two (lat, lon) points from a public OSRM server, trying a backup server if the first fails."""
    params = {"overview": "full", "geometries": "geojson", "steps": "true"}
    for i, server in enumerate(ROUTE_SERVERS):
        try:
            r = requests.get(f"{server}/{a[1]},{a[0]};{b[1]},{b[0]}", params=params, headers=HEADERS, timeout=TIMEOUT)
            r.raise_for_status()
            data = r.json()
            break
        except requests.RequestException:
            if i == len(ROUTE_SERVERS) - 1:
                raise
    if data.get("code") != "Ok" or not data.get("routes"):
        return None
    route = data["routes"][0]
    steps = [{"distance": s["distance"], "ref": s.get("ref", ""), "name": s.get("name", "")}
             for leg in route["legs"] for s in leg["steps"]]
    return {"coords": [(c[1], c[0]) for c in route["geometry"]["coordinates"]],   # (lat, lon)
            "distance_km": route["distance"] / 1000, "duration_h": route["duration"] / 3600, "steps": steps}


def km_between(p, q):
    """Straight-line distance between two (lat, lon) points (haversine formula)."""
    lat1, lon1, lat2, lon2 = map(math.radians, (*p, *q))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


def road_at(steps, km):
    """The road reference (e.g. 'M6', 'A41') at a distance along the route, from OSRM's turn-by-turn steps."""
    done = 0.0
    for s in steps:
        done += s["distance"] / 1000
        if done >= km:
            ref = (s["ref"] or "").split(";")[0].strip()
            return ref or s["name"] or "local road"
    return "local road"


def road_class(ref):
    """Map a road reference to the STATS19 road class and a typical speed limit and road type.
    These are assumptions (real limits vary), stated on the page."""
    r = ref.upper().replace(" ", "")
    if r.startswith("M") or "(M)" in r:
        return {"label": "Motorway", "first_road_class": 1, "speed_limit": 70, "road_type": 3, "urban_or_rural_area": 2}
    if r.startswith("A"):
        return {"label": "A road", "first_road_class": 3, "speed_limit": 60, "road_type": 6, "urban_or_rural_area": 2}
    if r.startswith("B"):
        return {"label": "B road", "first_road_class": 4, "speed_limit": 60, "road_type": 6, "urban_or_rural_area": 2}
    return {"label": "Local road", "first_road_class": 6, "speed_limit": 30, "road_type": 6, "urban_or_rural_area": 1}


def nearest_town(lat, lon, max_km=30):
    """The closest of the built-in towns, if one is within max_km."""
    name, (tlat, tlon) = min(TOWNS.items(), key=lambda kv: km_between((lat, lon), kv[1]))
    return name.title().replace("Upon", "upon") if km_between((lat, lon), (tlat, tlon)) <= max_km else None


def friendly_place(ref, label, mid):
    """Everyday description of a stretch, e.g. 'M4 motorway near Reading' instead of just 'M4'."""
    if label == "Motorway":
        road = f"{ref} motorway"
    elif label == "A road":
        road = f"{ref} main road"
    elif label == "B road":
        road = f"{ref} road"
    else:
        road = "local roads" if ref in ("", "local road") else ref
    town = nearest_town(*mid)
    return f"{road} near {town}" if town else road


def split_sections(route, depart: datetime):
    """Cut the route into pieces of about SECTION_KM and work out when the driver reaches each one."""
    coords = route["coords"]
    total_km = sum(km_between(coords[i - 1], coords[i]) for i in range(1, len(coords)))
    sections, current, start_km, done_km = [], [coords[0]], 0.0, 0.0
    for i in range(1, len(coords)):
        done_km += km_between(coords[i - 1], coords[i])
        current.append(coords[i])
        if done_km - start_km >= SECTION_KM or i == len(coords) - 1:
            mid_km = (start_km + done_km) / 2
            arrive = depart + timedelta(hours=route["duration_h"] * mid_km / max(total_km, 1e-9))
            ref = road_at(route["steps"], mid_km * route["distance_km"] / max(total_km, 1e-9))
            mid = current[len(current) // 2]
            info = road_class(ref)
            sections.append({"points": current, "start_km": start_km, "end_km": done_km, "time": arrive, "mid": mid,
                             "road": ref, "place": friendly_place(ref, info["label"], mid), **info})
            current, start_km = [coords[i]], done_km
    return sections


def forecast_features(fb, lat, lon, when: datetime):
    """One row of forecast-model inputs for the square containing (lat, lon) at a given time, or None if outside the data."""
    key = (math.floor(lat / fb["cell_lat"]), math.floor(lon / fb["cell_lon"]))
    cell = fb["lookup"].get(key)
    if cell is None:
        return None
    slot = when.hour // 4
    day = when.date()
    return {"lat": fb["centre"][cell][0], "lon": fb["centre"][cell][1], "usual_rate": fb["usual"].get((cell, slot), 0.0),
            "slot": slot, "day_of_week": day.weekday(), "month": day.month,
            "is_bank_holiday": int(day in core.BANK_HOLIDAYS), "is_christmas_day": int(day.month == 12 and day.day == 25),
            "lockdown_2021": 0}


def prepare_forecast_bundle(fb):
    """Add quick lookup tables to the saved forecast bundle."""
    cells = pd.DataFrame(fb["cells"])
    usual = pd.DataFrame(fb["usual"])
    fb = dict(fb)
    fb["lookup"] = {(int(i), int(j)): int(c) for i, j, c in zip(cells["cell_i"], cells["cell_j"], cells["cell"])}
    fb["centre"] = {int(c): (float(a), float(o)) for c, a, o in zip(cells["cell"], cells["lat"], cells["lon"])}
    fb["usual"] = {(int(c), int(s)): float(u) for c, s, u in zip(usual["cell"], usual["slot"], usual["usual_rate"])}
    return fb


def forecast_sections(fb, sections):
    """For each section: expected collisions in its square for that 4-hour slot, compared with a normal
    weekday (Tuesday, not a holiday) at the same time of day in the same month."""
    rows, normal_rows, ok = [], [], []
    for s in sections:
        f = forecast_features(fb, s["mid"][0], s["mid"][1], s["time"])
        ok.append(f is not None)
        if f:
            rows.append(f)
            normal_rows.append(dict(f, day_of_week=1, is_bank_holiday=0, is_christmas_day=0))
    if rows:
        pred = fb["model"].predict(pd.DataFrame(rows)[fb["features"]].astype("float32"))
        normal = fb["model"].predict(pd.DataFrame(normal_rows)[fb["features"]].astype("float32"))
    k = 0
    for s, has in zip(sections, ok):
        if has:
            s["expected"], s["normal"] = float(pred[k]), float(normal[k])
            s["ratio"] = s["expected"] / max(s["normal"], 1e-9)
            s["level"] = "Higher than usual" if s["ratio"] > 1.10 else "Lower than usual" if s["ratio"] < 0.90 else "Typical"
            k += 1
        else:
            s["expected"] = s["normal"] = s["ratio"] = None
            s["level"] = "No data"
    return sections


def is_dark(when: datetime):
    rise, sets = SUN[when.month]
    h = when.hour + when.minute / 60
    return h < rise or h > sets


def section_scenario(s, weather_code, surface_code, my_vehicle):
    """A Scenario Lab scenario for one section: its road (from the road class assumptions), the time the driver
    reaches it, the chosen weather, and a collision between the user's vehicle and a car."""
    dark = is_dark(s["time"])
    lit = s["urban_or_rural_area"] == 1
    vehicles = sorted({my_vehicle, "veh_car"})
    return dict(first_road_class=s["first_road_class"], road_type=s["road_type"], speed_limit=s["speed_limit"],
                urban_or_rural_area=s["urban_or_rural_area"], junction="Not at a junction",
                light_conditions=(4 if lit else 6) if dark else 1, weather_conditions=weather_code,
                road_surface_conditions=surface_code, day=s["time"].date(), hour=s["time"].hour, vehicles=vehicles,
                pedestrian_involved=False, number_of_vehicles=2, young_driver=False, older_driver=False)
