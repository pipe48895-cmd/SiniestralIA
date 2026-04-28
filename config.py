"""
Configuración central del Sistema Multi-Agente
Siniestralidad Vial - Bogotá D.C.
"""
import os

# ─── OLLAMA ───────────────────────────────────────────────────────────────────
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")  # ULTRA-RÁPIDO para Live Coding
OLLAMA_TIMEOUT  = int(os.getenv("OLLAMA_TIMEOUT", "35"))     # V4: evita esperas largas en exposición

# ─── OPEN-METEO (clima histórico y actual - sin API key) ──────────────────────
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_HISTORICAL_URL = "https://archive-api.open-meteo.com/v1/archive"
# Coordenadas centro de Bogotá
BOGOTA_LAT = 4.7110
BOGOTA_LON = -74.0721

# ─── DATOS ────────────────────────────────────────────────────────────────────
DATA_DIR       = os.path.join(os.path.dirname(__file__), "data")
RAW_DIR        = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR  = os.path.join(DATA_DIR, "processed")
MAPS_OUTPUT    = os.path.join(os.path.dirname(__file__), "maps", "output")

# Nombres de archivos esperados
SINIESTROS_FILE = os.path.join(PROCESSED_DIR, "siniestros_final_maestro_categorias.csv")
SINIESTROS_FALLBACK_FILE = os.path.join(PROCESSED_DIR, "siniestros_completos.csv")
SINIESTROS_GEOMETRY_FILE = os.path.join(RAW_DIR, "siniestros_viales.shp")
CLIMA_HISTORICO_FILE = os.path.join(PROCESSED_DIR, "clima_historico.csv")
POI_FILE = os.path.join(PROCESSED_DIR, "poi_bogota.geojson")
MALLA_VIAL_FILE = os.path.join(RAW_DIR, "malla_vial_bogota.geojson")
UPZ_SHAPE_FILE  = os.path.join(RAW_DIR, "upz_bogota.geojson")

# Nuevas capas de infraestructura
CAMARAS_FILE    = os.path.join(RAW_DIR, "camaras_salvavidas", "Camaras_Salvavidas_Bogota.shp")
SEMAFOROS_FILE  = os.path.join(RAW_DIR, "red_semaforica", "Red_Semafórica_de_Bogotá_D.C..shp")

# ─── OSM / PUNTOS DE INTERÉS ──────────────────────────────────────────────────
# Tipos de POI a descargar desde OpenStreetMap
POI_TYPES = {
    "amenity": ["school", "hospital", "police", "bus_station", "fuel"],
    "highway": ["traffic_signals", "crossing", "bus_stop"],
}

# ─── ANÁLISIS ────────────────────────────────────────────────────────────────
# Columnas esperadas (AJUSTADAS AL EXCEL CONSOLIDADO)
COLS = {
    "id_accidente": "CODIGO_ACCIDENTE",
    "id_shape":     "CODIGO_ACC",
    "lat":         "LATITUD",
    "lon":         "LONGITUD",
    "fecha":       "FECHA",
    "hora":        "HORA",
    "tipo":        "CLASE",             # De la hoja SINIESTROS
    "gravedad":    "GRAVEDAD",
    "victima":     "TIPO_VICTIMA_CONSOLIDADO", # Creada en el merge
    "localidad":   "LOCALIDAD",
    "upz":         "upz",
    "via":         "DIRECCION",         # Usando direccion como proxy de via
}

# Pesos para el score de priorización PO
PRIORITY_WEIGHTS = {
    "frecuencia_accidentes": 0.35,
    "gravedad_promedio":     0.30,
    "vulnerabilidad_pob":    0.20,
    "estado_via":            0.15,
}

# Si está en True, Ollama se usa para redactar la respuesta final con base en la evidencia ya calculada.
# Si Ollama no está abierto, el sistema usa automáticamente la respuesta base del motor de evidencia.
USE_LLM_SYNTHESIS = os.getenv("USE_LLM_SYNTHESIS", "0").strip() not in ["0", "false", "False", "no", "NO"]
