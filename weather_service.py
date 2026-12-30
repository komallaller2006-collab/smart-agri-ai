"""Current weather and a 7-day forecast from the Open-Meteo API.

Open-Meteo does not need an API key, so the dashboard works in a fresh clone.
City names are turned into coordinates with the Open-Meteo geocoding service.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import requests

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.utils import show_disclaimer

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TIMEOUT_SECONDS = 20


def geocode_city(city: str) -> dict[str, Any]:
    name = city.strip()
    if not name:
        raise ValueError("Type a city or village name.")
    response = requests.get(
        GEOCODE_URL,
        params={"name": name, "count": 1, "language": "en", "format": "json"},
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    results = response.json().get("results") or []
    if not results:
        raise ValueError(f"No place found for '{name}'. Try a nearby district name.")
    place = results[0]
    return {
        "name": place.get("name", name),
        "admin": place.get("admin1", ""),
        "country": place.get("country", ""),
        "latitude": place["latitude"],
        "longitude": place["longitude"],
    }


def get_weather(city: str) -> dict[str, Any]:
    place = geocode_city(city)
    response = requests.get(
        FORECAST_URL,
        params={
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": ",".join(
                [
                    "temperature_2m",
                    "relative_humidity_2m",
                    "precipitation",
                    "wind_speed_10m",
                    "weather_code",
                ]
            ),
            "daily": ",".join(
                [
                    "weather_code",
                    "temperature_2m_max",
                    "temperature_2m_min",
                    "precipitation_sum",
                    "wind_speed_10m_max",
                    "relative_humidity_2m_mean",
                ]
            ),
            "timezone": "auto",
            "forecast_days": 7,
        },
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    payload = response.json()
    current = payload.get("current") or {}
    daily = payload.get("daily") or {}
    forecast = pd.DataFrame(
        {
            "date": daily.get("time", []),
            "temp_max": daily.get("temperature_2m_max", []),
            "temp_min": daily.get("temperature_2m_min", []),
            "rain_mm": daily.get("precipitation_sum", []),
            "humidity": daily.get("relative_humidity_2m_mean", []),
            "wind_kmh": daily.get("wind_speed_10m_max", []),
        }
    )
    if forecast.empty:
        raise RuntimeError("The weather service returned no forecast days.")
    return {"place": place, "current": current, "forecast": forecast}


def farming_note(forecast: pd.DataFrame) -> str:
    next_rain = float(forecast["rain_mm"].iloc[:2].sum())
    hottest = float(forecast["temp_max"].max())
    notes = []
    if next_rain >= 5:
        notes.append("Rain is likely in the next two days. Delay spraying so the chemical is not washed off.")
    else:
        notes.append("The next two days look fairly dry, which is a better window for spraying if the crop needs it.")
    if hottest >= 35:
        notes.append("A hot day is in this week. Irrigate in the morning and avoid spraying at noon.")
    return " ".join(notes)


def render_weather_page() -> None:
    import plotly.express as px
    import streamlit as st

    st.header("Weather dashboard")
    st.write("Current conditions and the next 7 days. Data comes from Open-Meteo.")
    city = st.text_input("Village, city, or district", value="Hisar")
    if st.button("Get weather", type="primary"):
        st.session_state["weather_city"] = city
    selected = st.session_state.get("weather_city", "Hisar")
    try:
        report = _cached_weather(selected)
    except requests.RequestException:
        st.error("The weather service did not respond. Check your internet connection and try again.")
        return
    except Exception as error:
        st.error(str(error))
        return

    place = report["place"]
    current = report["current"]
    forecast = report["forecast"]
    st.subheader(f"{place['name']}, {place['admin']} {place['country']}".replace("  ", " ").strip())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Temperature", f"{current.get('temperature_2m', '–')} °C")
    c2.metric("Humidity", f"{current.get('relative_humidity_2m', '–')} %")
    c3.metric("Rain now", f"{current.get('precipitation', '–')} mm")
    c4.metric("Wind", f"{current.get('wind_speed_10m', '–')} km/h")
    show_disclaimer(farming_note(forecast))

    temperature = px.line(
        forecast,
        x="date",
        y=["temp_max", "temp_min"],
        markers=True,
        labels={"value": "°C", "date": "Date", "variable": "Reading"},
        title="7-day temperature",
    )
    temperature.update_layout(legend_title_text="")
    st.plotly_chart(temperature, use_container_width=True)

    rain = px.bar(
        forecast,
        x="date",
        y="rain_mm",
        labels={"rain_mm": "Rain (mm)", "date": "Date"},
        title="7-day rain",
    )
    st.plotly_chart(rain, use_container_width=True)
    st.dataframe(
        forecast.rename(
            columns={
                "date": "Date",
                "temp_max": "Max °C",
                "temp_min": "Min °C",
                "rain_mm": "Rain mm",
                "humidity": "Humidity %",
                "wind_kmh": "Wind km/h",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )


def _cached_weather(city: str) -> dict[str, Any]:
    import streamlit as st

    @st.cache_data(ttl=1800, show_spinner=False)
    def _load(name: str) -> dict[str, Any]:
        report = get_weather(name)
        report["forecast"] = report["forecast"].to_dict(orient="list")
        return report

    report = _load(city.strip())
    restored = dict(report)
    restored["forecast"] = pd.DataFrame(report["forecast"])
    return restored
