"""External API tools: Weather (Open-Meteo + fallback) and Warehouse/Cold Storage."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)

CITY_COORDS: dict[str, tuple[float, float]] = {
    "lucknow": (26.8467, 80.9462),
    "kanpur": (26.4499, 80.3319),
    "varanasi": (25.3176, 82.9739),
    "delhi": (28.6139, 77.2090),
    "jaipur": (26.9124, 75.7873),
    "patna": (25.5941, 85.1376),
    "nashik": (19.9975, 73.7898),
    "pune": (18.5204, 73.8567),
    "indore": (22.7196, 75.8577),
    "bhopal": (23.2599, 77.4126),
    "nagpur": (21.1458, 79.0882),
    "hyderabad": (17.3850, 78.4867),
    "bengaluru": (12.9716, 77.5946),
    "chennai": (13.0827, 80.2707),
    "kolkata": (22.5726, 88.3639),
    "ludhiana": (30.9010, 75.8573),
    "amritsar": (31.6340, 74.8723),
}

WAREHOUSE_DATA: dict[str, list[dict[str, Any]]] = {
    "lucknow": [
        {
            "name": "Awadh Agro Cold Storage",
            "type": "cold_storage",
            "crops": ["potato", "onion", "tomato"],
            "available_capacity_mt": 420,
            "total_capacity_mt": 1500,
            "rate_per_quintal_month_inr": 135,
            "temperature_c": 3.2,
            "humidity_pct": 91,
        },
        {
            "name": "Gomti Grain Godown",
            "type": "dry_warehouse",
            "crops": ["wheat", "paddy", "pulses"],
            "available_capacity_mt": 680,
            "total_capacity_mt": 2000,
            "rate_per_quintal_month_inr": 28,
            "temperature_c": 24.0,
            "humidity_pct": 52,
        },
    ],
    "kanpur": [
        {
            "name": "Ganga Kisan Cold Chain",
            "type": "cold_storage",
            "crops": ["potato", "pea", "carrot"],
            "available_capacity_mt": 310,
            "total_capacity_mt": 1200,
            "rate_per_quintal_month_inr": 128,
            "temperature_c": 2.8,
            "humidity_pct": 92,
        }
    ],
    "nashik": [
        {
            "name": "Sahyadri Onion Storage Hub",
            "type": "ventilated_warehouse",
            "crops": ["onion", "garlic", "grapes"],
            "available_capacity_mt": 540,
            "total_capacity_mt": 1800,
            "rate_per_quintal_month_inr": 95,
            "temperature_c": 26.0,
            "humidity_pct": 66,
        }
    ],
    "jaipur": [
        {
            "name": "Marudhara Agri Warehouse",
            "type": "dry_warehouse",
            "crops": ["wheat", "mustard", "bajra", "gram"],
            "available_capacity_mt": 790,
            "total_capacity_mt": 2200,
            "rate_per_quintal_month_inr": 24,
            "temperature_c": 25.0,
            "humidity_pct": 48,
        }
    ],
}


def extract_city(query: str, default_city: str | None = "Lucknow") -> str:
    q = query.lower()
    for city in CITY_COORDS:
        if city in q:
            return city.title()
    return (default_city or "Lucknow").strip().title()


class ToolsService:
    """Weather and Warehouse tool execution with reliable fallback data."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def get_weather(self, location: str) -> dict[str, Any]:
        city = location.strip().title()
        lat, lon = CITY_COORDS.get(city.lower(), CITY_COORDS["lucknow"])

        if self.settings.external_mode != "fallback":
            params = {
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "forecast_days": 2,
                "timezone": "Asia/Kolkata",
            }
            try:
                async with httpx.AsyncClient(timeout=self.settings.request_timeout_seconds) as client:
                    resp = await client.get(self.settings.weather_api_url, params=params)
                    resp.raise_for_status()
                    payload = resp.json()
                    cur = payload.get("current", {})
                    daily = payload.get("daily", {})
                    return {
                        "tool": "weather_api",
                        "status": "live",
                        "data": {
                            "location": city,
                            "temperature_c": cur.get("temperature_2m"),
                            "humidity_pct": cur.get("relative_humidity_2m"),
                            "wind_speed_kmh": cur.get("wind_speed_10m"),
                            "precipitation_mm": cur.get("precipitation"),
                            "tomorrow_max_c": (daily.get("temperature_2m_max") or [None, None])[1],
                            "tomorrow_min_c": (daily.get("temperature_2m_min") or [None, None])[1],
                            "rain_probability_pct": (daily.get("precipitation_probability_max") or [None])[0],
                            "source": "open-meteo",
                        },
                    }
            except Exception as exc:
                logger.warning("Weather API live call failed (%s); using regional fallback.", exc)

        # Reliable offline fallback so hackathon demos never break
        return {
            "tool": "weather_api",
            "status": "fallback",
            "data": {
                "location": city,
                "temperature_c": 24.5,
                "humidity_pct": 58,
                "wind_speed_kmh": 11.2,
                "precipitation_mm": 0.0,
                "tomorrow_max_c": 26.0,
                "tomorrow_min_c": 13.5,
                "rain_probability_pct": 15,
                "advisory": "Clear dry window suitable for harvesting, spraying, or grain transport.",
                "source": "offline_fallback",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        }

    async def get_warehouse_status(self, location: str, query: str = "") -> dict[str, Any]:
        city = location.strip().title()
        facilities = WAREHOUSE_DATA.get(city.lower(), WAREHOUSE_DATA["lucknow"])
        q = query.lower()

        # Filter if query specifies a crop
        matched = [
            f
            for f in facilities
            if any(crop in q for crop in f["crops"])
        ]
        selected = matched or facilities

        return {
            "tool": "warehouse_api",
            "status": "fallback",
            "data": {
                "location": city,
                "count": len(selected),
                "facilities": selected,
                "note": "Demo warehouse inventory (swap WAREHOUSE_DATA with your live DB/e-NAM/WDRA API).",
            },
        }
