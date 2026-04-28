"""
Herramienta de clima — Open-Meteo API (sin API key, gratuita)
Obtiene condiciones climáticas históricas y actuales para Bogotá.
"""
import requests
from datetime import datetime, date, timedelta
from typing import Optional
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import OPEN_METEO_URL, OPEN_METEO_HISTORICAL_URL, BOGOTA_LAT, BOGOTA_LON


# Códigos WMO → descripción legible
WMO_CODES = {
    0: "Despejado", 1: "Mayormente despejado", 2: "Parcialmente nublado",
    3: "Nublado", 45: "Niebla", 48: "Escarcha", 51: "Llovizna leve",
    53: "Llovizna moderada", 55: "Llovizna intensa", 61: "Lluvia leve",
    63: "Lluvia moderada", 65: "Lluvia intensa", 71: "Nevada leve",
    73: "Nevada moderada", 75: "Nevada intensa", 80: "Chubascos leves",
    81: "Chubascos moderados", 82: "Chubascos intensos", 95: "Tormenta",
    96: "Tormenta con granizo", 99: "Tormenta con granizo fuerte",
}


def get_current_weather() -> dict:
    """Obtiene el clima actual de Bogotá."""
    params = {
        "latitude": BOGOTA_LAT, "longitude": BOGOTA_LON,
        "current": ["temperature_2m", "relative_humidity_2m", "precipitation",
                    "weather_code", "wind_speed_10m", "visibility"],
        "timezone": "America/Bogota",
    }
    try:
        r = requests.get(OPEN_METEO_URL, params=params, timeout=10)
        r.raise_for_status()
        data = r.json().get("current", {})
        code = data.get("weather_code", 0)
        return {
            "temperatura_c":   data.get("temperature_2m"),
            "humedad_pct":     data.get("relative_humidity_2m"),
            "precipitacion_mm":data.get("precipitation"),
            "viento_kmh":      data.get("wind_speed_10m"),
            "visibilidad_m":   data.get("visibility"),
            "condicion":       WMO_CODES.get(code, "Desconocido"),
            "codigo_wmo":      code,
            "riesgo_clima":    _calc_weather_risk(data),
            "timestamp":       datetime.now().isoformat(),
        }
    except Exception as e:
        return {"error": str(e), "condicion": "No disponible", "riesgo_clima": "bajo"}


def get_historical_weather(start_date: str, end_date: str) -> dict:
    """
    Obtiene datos climáticos históricos diarios para Bogotá.
    start_date / end_date: formato 'YYYY-MM-DD'
    """
    params = {
        "latitude": BOGOTA_LAT, "longitude": BOGOTA_LON,
        "start_date": start_date, "end_date": end_date,
        "daily": ["precipitation_sum", "temperature_2m_max", "temperature_2m_min",
                  "weather_code", "wind_speed_10m_max"],
        "timezone": "America/Bogota",
    }
    try:
        r = requests.get(OPEN_METEO_HISTORICAL_URL, params=params, timeout=30)
        r.raise_for_status()
        daily = r.json().get("daily", {})
        return {
            "fechas":             daily.get("time", []),
            "precipitacion_mm":   daily.get("precipitation_sum", []),
            "temp_max":           daily.get("temperature_2m_max", []),
            "temp_min":           daily.get("temperature_2m_min", []),
            "codigos_wmo":        daily.get("weather_code", []),
            "viento_max_kmh":     daily.get("wind_speed_10m_max", []),
        }
    except Exception as e:
        return {"error": str(e)}


def classify_weather_for_accident_risk(weather_data: dict) -> str:
    """
    Clasifica el nivel de riesgo de accidente dado un dict de clima actual.
    Retorna: 'ALTO', 'MEDIO', 'BAJO'
    """
    prec  = weather_data.get("precipitacion_mm", 0) or 0
    vis   = weather_data.get("visibilidad_m", 10000) or 10000
    viento= weather_data.get("viento_kmh", 0) or 0
    code  = weather_data.get("codigo_wmo", 0) or 0

    score = 0
    if prec > 5:    score += 3
    elif prec > 1:  score += 1
    if vis < 1000:  score += 3
    elif vis < 5000:score += 1
    if viento > 50: score += 2
    if code >= 95:  score += 3
    elif code >= 61:score += 2
    elif code >= 51:score += 1

    if score >= 5: return "ALTO"
    if score >= 2: return "MEDIO"
    return "BAJO"


def _calc_weather_risk(data: dict) -> str:
    return classify_weather_for_accident_risk({
        "precipitacion_mm": data.get("precipitation"),
        "visibilidad_m":    data.get("visibility"),
        "viento_kmh":       data.get("wind_speed_10m"),
        "codigo_wmo":       data.get("weather_code"),
    })


def get_weather_summary() -> str:
    """Retorna un resumen textual del clima actual para el LLM."""
    w = get_current_weather()
    if "error" in w:
        return "Información climática no disponible en este momento."
    return (
        f"Clima actual en Bogotá: {w['condicion']}, "
        f"temperatura {w['temperatura_c']}°C, "
        f"precipitación {w['precipitacion_mm']} mm, "
        f"humedad {w['humedad_pct']}%, "
        f"viento {w['viento_kmh']} km/h. "
        f"Nivel de riesgo por clima: **{w['riesgo_clima'].upper()}**."
    )
