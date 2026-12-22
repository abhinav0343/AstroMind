"""
Stage 5.4: Live & Ephemeris Astronomy Services.

Separates static LLM knowledge from real-time astronomical observations:
1. Local Offline Astronomical Math (`ephem`): Moon phase, next full/new moon,
   planet sky visibility (altitude/azimuth/constellation) for user lat/lon/time,
   and upcoming major meteor showers.
2. Online External Feeds (when internet enabled): NASA APOD, NASA Near-Earth Objects,
   Spaceflight News API, and live ISS coordinates.
"""

from datetime import datetime, timezone
from typing import Any
import ephem
import requests

from src.utils import load_config


METEOR_SHOWERS = [
    {"name": "Quadrantids", "month": 1, "day": 3, "zhr": 120, "parent": "2003 EH1"},
    {"name": "Lyrids", "month": 4, "day": 22, "zhr": 18, "parent": "Comet Thatcher"},
    {"name": "Eta Aquariids", "month": 5, "day": 6, "zhr": 50, "parent": "Comet Halley"},
    {"name": "Perseids", "month": 8, "day": 12, "zhr": 100, "parent": "Comet Swift-Tuttle"},
    {"name": "Orionids", "month": 10, "day": 21, "zhr": 20, "parent": "Comet Halley"},
    {"name": "Leonids", "month": 11, "day": 17, "zhr": 15, "parent": "Comet Tempel-Tuttle"},
    {"name": "Geminids", "month": 12, "day": 14, "zhr": 120, "parent": "3200 Phaethon"},
    {"name": "Ursids", "month": 12, "day": 22, "zhr": 10, "parent": "Comet 8P/Tuttle"},
]


def get_local_sky_ephemeris(
    lat: float = 28.6139,
    lon: float = 77.2090,
    dt_utc: datetime | None = None,
) -> dict[str, Any]:
    """Computes live Moon phase, planet positions, and meteor showers offline."""
    now = dt_utc or datetime.now(timezone.utc)
    obs = ephem.Observer()
    obs.lat = str(lat)
    obs.lon = str(lon)
    obs.date = now.strftime("%Y/%m/%d %H:%M:%S")

    moon = ephem.Moon(obs)
    illum = float(moon.phase)
    prev_new = ephem.previous_new_moon(obs.date)
    lunar_age = float(obs.date - prev_new)

    if lunar_age < 1.8:
        phase_name = "New Moon"
    elif lunar_age < 6.5:
        phase_name = "Waxing Crescent"
    elif lunar_age < 8.5:
        phase_name = "First Quarter"
    elif lunar_age < 13.8:
        phase_name = "Waxing Gibbous"
    elif lunar_age < 15.8:
        phase_name = "Full Moon"
    elif lunar_age < 21.0:
        phase_name = "Waning Gibbous"
    elif lunar_age < 23.0:
        phase_name = "Third Quarter"
    else:
        phase_name = "Waning Crescent"

    bodies = {
        "Mercury": ephem.Mercury(),
        "Venus": ephem.Venus(),
        "Mars": ephem.Mars(),
        "Jupiter": ephem.Jupiter(),
        "Saturn": ephem.Saturn(),
    }
    planets = []
    for name, body in bodies.items():
        body.compute(obs)
        alt_deg = float(body.alt) * 180.0 / 3.141592653589793
        az_deg = float(body.az) * 180.0 / 3.141592653589793
        constellation = ephem.constellation(body)[1]
        planets.append({
            "planet": name,
            "altitude_deg": round(alt_deg, 1),
            "azimuth_deg": round(az_deg, 1),
            "above_horizon_now": alt_deg > 0,
            "constellation": constellation,
            "magnitude": round(float(body.mag), 2),
        })

    # Upcoming meteor showers sorted by days until peak
    upcoming_showers = []
    for sh in METEOR_SHOWERS:
        peak = datetime(now.year, sh["month"], sh["day"], tzinfo=timezone.utc)
        delta_days = (peak - now).days
        if delta_days < -5:
            peak = datetime(now.year + 1, sh["month"], sh["day"], tzinfo=timezone.utc)
            delta_days = (peak - now).days
        upcoming_showers.append({
            "name": sh["name"],
            "peak_date": peak.strftime("%Y-%m-%d"),
            "days_until_peak": delta_days,
            "expected_zhr": sh["zhr"],
            "parent_body": sh["parent"],
        })
    upcoming_showers.sort(key=lambda x: x["days_until_peak"])

    return {
        "timestamp_utc": now.strftime("%Y-%m-%d %H:%M UTC"),
        "observer": {"lat": lat, "lon": lon},
        "moon": {
            "phase_name": phase_name,
            "illumination_pct": round(illum, 1),
            "lunar_age_days": round(lunar_age, 1),
            "next_full_moon_utc": str(ephem.next_full_moon(obs.date)),
            "next_new_moon_utc": str(ephem.next_new_moon(obs.date)),
        },
        "planets": planets,
        "upcoming_meteor_showers": upcoming_showers[:4],
    }


def fetch_nasa_live_feeds() -> dict[str, Any]:
    """Fetches NASA APOD, Near-Earth Objects, and Spaceflight News when online."""
    cfg = load_config()["live_api"]
    api_key = cfg["nasa_api_key"]
    results: dict[str, Any] = {"online": True}

    # 1. NASA APOD
    try:
        r = requests.get(cfg["apod_url"], params={"api_key": api_key}, timeout=8)
        if r.status_code == 200:
            data = r.json()
            results["apod"] = {
                "title": data.get("title"),
                "date": data.get("date"),
                "explanation": data.get("explanation"),
                "url": data.get("url"),
                "media_type": data.get("media_type"),
            }
    except Exception as e:
        results["apod_error"] = str(e)

    # 2. NASA Near-Earth Objects today
    try:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        r = requests.get(
            cfg["neows_url"],
            params={"start_date": today, "end_date": today, "api_key": api_key},
            timeout=8,
        )
        if r.status_code == 200:
            data = r.json()
            neos = data.get("near_earth_objects", {}).get(today, [])
            parsed_neos = []
            for n in neos[:6]:
                ca = n.get("close_approach_data", [{}])[0]
                diam = n.get("estimated_diameter", {}).get("meters", {})
                parsed_neos.append({
                    "name": n.get("name"),
                    "hazardous": n.get("is_potentially_hazardous_asteroid", False),
                    "diameter_m_max": round(float(diam.get("estimated_diameter_max", 0)), 1),
                    "miss_distance_km": round(float(ca.get("miss_distance", {}).get("kilometers", 0)), 0),
                    "velocity_kph": round(float(ca.get("relative_velocity", {}).get("kilometers_per_hour", 0)), 0),
                })
            results["near_earth_objects"] = parsed_neos
            results["neo_total_today"] = len(neos)
    except Exception as e:
        results["neo_error"] = str(e)

    # 3. Spaceflight News
    try:
        r = requests.get(cfg["spaceflight_news_url"], params={"limit": 5}, timeout=8)
        if r.status_code == 200:
            articles = r.json().get("results", [])
            results["news"] = [
                {
                    "title": a.get("title"),
                    "news_site": a.get("news_site"),
                    "published_at": (a.get("published_at") or "")[:10],
                    "url": a.get("url"),
                }
                for a in articles
            ]
    except Exception as e:
        results["news_error"] = str(e)

    if "apod" not in results and "near_earth_objects" not in results and "news" not in results:
        results["online"] = False

    return results
