"""
Modulo de clima historico — Open-Meteo Archive API.
Correlaciona fechas de accidentes con condiciones climaticas.
https://open-meteo.com/en/docs/historical-weather-api
"""
import requests, json, os
import pandas as pd
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import PROCESSED_DIR

CACHE_FILE = os.path.join(PROCESSED_DIR, "clima_historico.csv")
BOGOTA_LAT = 4.711
BOGOTA_LON = -74.072


def fetch_historical_weather(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Descarga clima historico de Bogota desde Open-Meteo.
    start_date, end_date: formato 'YYYY-MM-DD'
    Retorna DataFrame con: fecha, temp_max, temp_min, precipitacion, viento, codigo_clima
    """
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": BOGOTA_LAT,
        "longitude": BOGOTA_LON,
        "start_date": start_date,
        "end_date": end_date,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,"
                 "windspeed_10m_max,weathercode",
        "timezone": "America/Bogota",
    }
    try:
        r = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
        daily = data.get("daily", {})
        df = pd.DataFrame({
            "fecha":          pd.to_datetime(daily.get("time", [])),
            "temp_max":       daily.get("temperature_2m_max", []),
            "temp_min":       daily.get("temperature_2m_min", []),
            "precipitacion":  daily.get("precipitation_sum", []),
            "viento_max":     daily.get("windspeed_10m_max", []),
            "codigo_clima":   daily.get("weathercode", []),
        })
        # Clasificar condicion climatica
        df["condicion"] = df["codigo_clima"].apply(_weather_code_to_text)
        df["lluvia"] = df["precipitacion"].apply(
            lambda x: "Fuerte" if x > 10 else "Moderada" if x > 2 else "Leve" if x > 0 else "Seco")
        return df
    except Exception as e:
        print(f"[ClimaHistorico] Error: {e}")
        return pd.DataFrame()


def correlate_accidents_with_weather(gdf, weather_df: pd.DataFrame) -> dict:
    """
    Cruza datos de accidentes con clima historico por fecha.
    Retorna estadisticas de correlacion.
    """
    if weather_df.empty or gdf is None:
        return {}

    # Asegurar que la columna fecha existe
    fecha_col = None
    for col in ["fecha", "FECHA", "fecha_accidente"]:
        if col in gdf.columns:
            fecha_col = col
            break
    if fecha_col is None:
        return {}

    gdf = gdf.copy()
    gdf["fecha_dia"] = pd.to_datetime(gdf[fecha_col], errors="coerce").dt.date
    weather_df = weather_df.copy()
    weather_df["fecha_dia"] = weather_df["fecha"].dt.date

    merged = gdf.merge(weather_df, on="fecha_dia", how="left")

    stats = {}

    # Accidentes en lluvia vs seco
    if "lluvia" in merged.columns:
        lluvia_counts = merged["lluvia"].value_counts().to_dict()
        stats["accidentes_por_lluvia"] = lluvia_counts

        # Gravedad media por condicion de lluvia
        if "gravedad_num" in merged.columns:
            grav_lluvia = merged.groupby("lluvia")["gravedad_num"].mean().round(2).to_dict()
            stats["gravedad_por_lluvia"] = grav_lluvia

    # Accidentes por condicion climatica
    if "condicion" in merged.columns:
        cond_counts = merged["condicion"].value_counts().head(5).to_dict()
        stats["accidentes_por_condicion"] = cond_counts

    # Correlacion temperatura
    if "temp_max" in merged.columns and "gravedad_num" in merged.columns:
        try:
            corr = merged[["temp_max", "gravedad_num"]].corr().iloc[0, 1]
            stats["correlacion_temp_gravedad"] = round(corr, 3)
        except Exception:
            pass

    # Precipitacion promedio en dias con accidentes fatales vs no fatales
    if "precipitacion" in merged.columns and "gravedad_num" in merged.columns:
        fatal_precip = merged[merged["gravedad_num"] == 3]["precipitacion"].mean()
        no_fatal_precip = merged[merged["gravedad_num"] < 3]["precipitacion"].mean()
        stats["precip_media_fatales"] = round(fatal_precip, 2) if pd.notna(fatal_precip) else 0
        stats["precip_media_no_fatales"] = round(no_fatal_precip, 2) if pd.notna(no_fatal_precip) else 0

    return stats


def get_cached_weather(gdf) -> tuple:
    """
    Obtiene clima historico: de cache si existe, o lo descarga.
    Retorna (weather_df, correlation_stats)
    """
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    # Determinar rango de fechas
    fecha_col = None
    for col in ["fecha", "FECHA", "fecha_accidente"]:
        if col in gdf.columns:
            fecha_col = col
            break

    if fecha_col is None:
        return pd.DataFrame(), {}

    dates = pd.to_datetime(gdf[fecha_col], errors="coerce").dropna()
    if dates.empty:
        return pd.DataFrame(), {}

    start = dates.min().strftime("%Y-%m-%d")
    end = dates.max().strftime("%Y-%m-%d")

    # Intentar cache
    if os.path.exists(CACHE_FILE):
        try:
            weather_df = pd.read_csv(CACHE_FILE, parse_dates=["fecha"])
            print(f"[ClimaHistorico] Cache cargado: {len(weather_df)} dias")
            stats = correlate_accidents_with_weather(gdf, weather_df)
            return weather_df, stats
        except Exception:
            pass

    # Descargar
    print(f"[ClimaHistorico] Descargando clima {start} a {end}...")
    weather_df = fetch_historical_weather(start, end)
    if not weather_df.empty:
        weather_df.to_csv(CACHE_FILE, index=False)
        print(f"[ClimaHistorico] {len(weather_df)} dias guardados en cache")
    stats = correlate_accidents_with_weather(gdf, weather_df)
    return weather_df, stats


def _weather_code_to_text(code) -> str:
    """Convierte WMO weather code a texto."""
    if pd.isna(code):
        return "Desconocido"
    code = int(code)
    mapping = {
        0: "Despejado", 1: "Parcialmente nublado", 2: "Nublado", 3: "Cubierto",
        45: "Niebla", 48: "Niebla helada",
        51: "Llovizna leve", 53: "Llovizna moderada", 55: "Llovizna densa",
        61: "Lluvia leve", 63: "Lluvia moderada", 65: "Lluvia fuerte",
        71: "Nevada leve", 73: "Nevada moderada", 75: "Nevada fuerte",
        80: "Chubascos leves", 81: "Chubascos moderados", 82: "Chubascos fuertes",
        95: "Tormenta", 96: "Tormenta con granizo", 99: "Tormenta fuerte",
    }
    return mapping.get(code, f"Otro ({code})")
