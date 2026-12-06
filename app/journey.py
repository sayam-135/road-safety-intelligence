# ===== journey.py: THE ROUTE LOGIC FOR JOURNEY RISK =====
# Find places, get the driving route, split it into sections and forecast each section. No Streamlit code here.
"""Journey logic: find places, get the road route, split it into sections, and forecast each section."""
from datetime import datetime, timedelta
import math

import numpy as np
import pandas as pd
import requests

import core

# Settings for the free map services: who we are, how long to wait, and the length of each route section
HEADERS = {"User-Agent": "UK-Road-Safety-Intelligence/1.0 (university student project)"}   # map services ask apps to identify themselves
TIMEOUT = (6, 20)           # seconds to connect, seconds to wait for an answer
SECTION_KM = 20

# Approximate sunrise and sunset (local time, middle of England) for each month, used to decide day or dark.
# Rough sunrise and sunset times for each month (used to decide if it is dark)
SUN = {1: (8.0, 16.3), 2: (7.4, 17.2), 3: (6.4, 18.0), 4: (6.3, 19.8), 5: (5.3, 20.7), 6: (4.7, 21.4),
       7: (5.1, 21.2), 8: (5.9, 20.3), 9: (6.8, 19.2), 10: (7.6, 18.1), 11: (7.3, 16.3), 12: (8.1, 15.9)}

# Major towns and cities (approximate centre), so common journeys work without an online place search.
# Built-in list of towns with their coordinates, so common places work without the internet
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


# London is too big for one name, so well-known districts (used by the Accident Map and Road Hazards pages)
LONDON_DISTRICTS = {"westminster": (51.4975, -0.1357), "city of london": (51.5155, -0.0922), "camden": (51.5390, -0.1426),
          "islington": (51.5465, -0.1058), "hackney": (51.5450, -0.0553), "stratford": (51.5413, 0.0003),
          "southwark": (51.5035, -0.0804), "brixton": (51.4613, -0.1156), "lewisham": (51.4452, -0.0209),
          "greenwich": (51.4826, -0.0077), "wandsworth": (51.4571, -0.1931), "hammersmith": (51.4927, -0.2240),
          "ealing": (51.5130, -0.3089), "wembley": (51.5560, -0.2796), "tottenham": (51.5882, -0.0718),
          "walthamstow": (51.5839, -0.0199), "ilford": (51.5590, 0.0741), "croydon": (51.3762, -0.0982),
          "kingston upon thames": (51.4123, -0.3007), "romford": (51.5750, 0.1830), "hounslow": (51.4668, -0.3615),
          "enfield": (51.6523, -0.0807), "barnet": (51.6252, -0.1517), "bromley": (51.4039, 0.0198)}


# Ask a web service for data, trying once more if it times out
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


# Place name -> coordinates: built-in towns first, then Nominatim (OpenStreetMap), then Photon as a backup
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


# Two public route servers (OSRM); the second is used if the first fails
ROUTE_SERVERS = ["https://router.project-osrm.org/route/v1/driving",
                 "https://routing.openstreetmap.de/routed-car/route/v1/driving"]


# Northern Ireland is not in STATS19, so trips there are refused
def in_northern_ireland(lat, lon):
    """Rough box around Northern Ireland, which STATS19 doesn't cover. Scotland's Mull of Kintyre (55.3 N) stays outside it."""
    return 54.0 <= lat <= 55.25 and -8.2 <= lon <= -5.35


# Get the driving route (line on the map, distance, time, road names) between two points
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


# Straight-line distance in km between two points (haversine formula)
def km_between(p, q):
    """Straight-line distance between two (lat, lon) points (haversine formula)."""
    lat1, lon1, lat2, lon2 = map(math.radians, (*p, *q))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


# Which road (e.g. 'M6', 'A41') the route is on at a given distance
def road_at(steps, km):
    """The road reference (e.g. 'M6', 'A41') at a distance along the route, from OSRM's turn-by-turn steps."""
    done = 0.0
    for s in steps:
        done += s["distance"] / 1000
        if done >= km:
            ref = (s["ref"] or "").split(";")[0].strip()
            return ref or s["name"] or "local road"
    return "local road"


# Road number -> road type and typical speed limit (motorway 70, A/B roads 60, local roads 30)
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


# Nearest town to a point (used to name places along the route)
def nearest_town(lat, lon, max_km=30):
    """The closest of the built-in towns, if one is within max_km."""
    name, (tlat, tlon) = min(TOWNS.items(), key=lambda kv: km_between((lat, lon), kv[1]))
    return name.title().replace("Upon", "upon") if km_between((lat, lon), (tlat, tlon)) <= max_km else None


# A friendly name for a stretch, e.g. 'A30 near Exeter'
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


# Cut the route into sections of about 20 km, each with the time the driver reaches it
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


# For one section: find its area square and 4-hour slot, and build the forecast model's inputs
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


# Prepare the saved forecast model bundle (lookup of area squares) once
def prepare_forecast_bundle(fb):
    """Add quick lookup tables to the saved forecast bundle."""
    cells = pd.DataFrame(fb["cells"])
    usual = pd.DataFrame(fb["usual"])
    fb = dict(fb)
    fb["lookup"] = {(int(i), int(j)): int(c) for i, j, c in zip(cells["cell_i"], cells["cell_j"], cells["cell"])}
    fb["centre"] = {int(c): (float(a), float(o)) for c, a, o in zip(cells["cell"], cells["lat"], cells["lon"])}
    fb["usual"] = {(int(c), int(s)): float(u) for c, s, u in zip(usual["cell"], usual["slot"], usual["usual_rate"])}
    return fb


# Forecast expected collisions for every section and compare with a normal weekday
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


# Is it dark at this time? (before sunrise or after sunset for that month)
def is_dark(when: datetime):
    rise, sets = SUN[when.month]
    h = when.hour + when.minute / 60
    return h < rise or h > sets


# Build a Scenario Lab-style scenario for one section, so the severity model can rate it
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


# BEST TIME TO LEAVE: run the same journey for several departure hours and compare how serious a crash would be
def compare_departures(fb, bundle, presets, route, day, hours, weather_code, surface_code, my_vehicle, weather_series=None):
    """For each departure hour: the average chance that a crash on this trip would be fatal (and kill or seriously
    injure), the share of the drive in the dark, and the collisions usually expected in the areas passed (all traffic).
    Uses exactly the same steps as checking one journey, with every section predicted in one batch."""
    priors = np.asarray(bundle["class_priors"])
    results = []
    for h in hours:
        depart = datetime(day.year, day.month, day.day, int(h))
        secs = forecast_sections(fb, split_sections(route, depart))
        if weather_series:                                   # same route, so the sections line up with the forecast
            apply_route_weather(secs, weather_series)
        wx, sf = presets["options"]["weather_conditions"], presets["options"]["road_surface_conditions"]
        X = pd.concat([core.build_row(section_scenario(s, wx.get(s.get("weather"), weather_code),
                                                       sf.get(s.get("surface"), surface_code), my_vehicle), presets, bundle)
                       for s in secs], ignore_index=True)
        p = core.honest_proba(bundle, bundle["model"].predict_proba(X))
        known = [s["expected"] for s in secs if s["expected"] is not None]
        results.append({"hour": int(h), "depart": depart, "arrive": depart + timedelta(hours=route["duration_h"]),
                        "fatal": float(p[:, 2].mean()), "ksi": float((p[:, 1] + p[:, 2]).mean()),
                        "fatal_x": float(p[:, 2].mean() / priors[2]),
                        "dark_share": float(np.mean([is_dark(s["time"]) for s in secs])),
                        "wet_share": float(np.mean([s.get("surface", "Dry") != "Dry" for s in secs])) if weather_series else None,
                        "expected": float(sum(known)) if known else None})
    return results


# Approved hazard reports within max_km of the route (checks a thinned-out list of route points to stay fast)
def hazards_near_route(route, hazards, max_km=2.0):
    coords = route["coords"]
    step = max(1, len(coords) // 400)
    points = coords[::step] + [coords[-1]]
    near = []
    for h in hazards:
        if h.get("lat") is None or h.get("lon") is None:
            continue
        d = min(km_between((h["lat"], h["lon"]), q) for q in points)
        if d <= max_km:
            near.append(dict(h, km_from_route=round(d, 1)))
    return sorted(near, key=lambda h: h["km_from_route"])


# ----- weather along the route: a free forecast service (Open-Meteo), turned into STATS19 weather and road surface -----
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
FORECAST_DAYS_AHEAD = 15       # the free forecast covers about the next two weeks
WEATHER_DAYS_BACK = 60         # the service also keeps the hourly weather of recent past days, so recent trips can be checked
HIGH_WIND_KMH = 50             # strong winds; STATS19 has 'Fine, high winds' and 'Rain, high winds'


# One hour of forecast -> (STATS19 weather name, road surface name), using the WMO weather codes the service returns
def weather_to_stats19(code, rain_mm, temp_c, wind_kmh, recent_rain_mm=0.0):
    code = int(code if code is not None else 0)
    windy = (wind_kmh or 0) >= HIGH_WIND_KMH
    if code in (71, 73, 75, 77, 85, 86):
        weather = "Snow"
    elif code in (45, 48):
        weather = "Fog or mist"
    elif code >= 51 or (rain_mm or 0) >= 0.2:            # drizzle, rain, showers, thunderstorms
        weather = "Rain, high winds" if windy else "Rain"
    else:
        weather = "Fine, high winds" if windy else "Fine"
    wet = (rain_mm or 0) >= 0.2 or (recent_rain_mm or 0) >= 0.5 or weather.startswith("Rain")
    if weather == "Snow":
        surface = "Snow"
    elif temp_c is not None and temp_c <= 0.5 and (wet or temp_c <= -2):
        surface = "Frost or ice"
    elif wet:
        surface = "Wet or damp"
    else:
        surface = "Dry"
    return weather, surface


# Is there weather for this date? 'ok', 'too far ahead' or 'too long ago'
def weather_date_status(day, today):
    if day > today + timedelta(days=FORECAST_DAYS_AHEAD):
        return "too far ahead"
    if day < today - timedelta(days=WEATHER_DAYS_BACK):
        return "too long ago"
    return "ok"


# Fetch the hourly weather for every section's middle point in ONE request (from the day of travel to the day after,
# so later departure times are covered too). Future dates get the forecast; recent past dates get the weather the
# service recorded. Returns one hourly series per section, or None if the date is out of range or the service doesn't answer.
def fetch_route_weather(sections, today):
    if not sections:
        return None
    first = min(s["time"] for s in sections).date()
    last = min(max(s["time"] for s in sections).date() + timedelta(days=1), today + timedelta(days=FORECAST_DAYS_AHEAD))
    if weather_date_status(first, today) != "ok" or first > last:
        return None
    params = {"latitude": ",".join(f"{s['mid'][0]:.3f}" for s in sections),
              "longitude": ",".join(f"{s['mid'][1]:.3f}" for s in sections),
              "hourly": "weather_code,precipitation,temperature_2m,wind_speed_10m",
              "timezone": "Europe/London", "start_date": first.isoformat(), "end_date": last.isoformat()}
    try:
        data = _get(WEATHER_URL, params)
    except Exception:
        return None
    data = data if isinstance(data, list) else [data]
    if len(data) != len(sections) or not all("hourly" in d for d in data):
        return None
    return [d["hourly"] for d in data]


# Give each section the forecast weather and road surface for the hour the driver reaches it.
# Sections whose hour isn't in the forecast keep no weather (the page then uses the user's choice).
def apply_route_weather(sections, series):
    done = 0
    for s, h in zip(sections, series or []):
        stamp = s["time"].replace(minute=0, second=0, microsecond=0).strftime("%Y-%m-%dT%H:%M")
        times = h.get("time") or []
        if stamp not in times:
            continue
        i = times.index(stamp)
        if h["weather_code"][i] is None or h["temperature_2m"][i] is None:   # an hour the service has no value for
            continue
        rain = h["precipitation"][i] or 0.0
        recent = sum((x or 0.0) for x in h["precipitation"][max(0, i - 3):i])
        s["weather"], s["surface"] = weather_to_stats19(h["weather_code"][i], rain, h["temperature_2m"][i],
                                                        h["wind_speed_10m"][i], recent)
        s["forecast_weather"] = {"temp_c": h["temperature_2m"][i], "rain_mm": rain, "wind_kmh": h["wind_speed_10m"][i]}
        done += 1
    return done
