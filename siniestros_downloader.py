"""
Modulo para descargar el dataset HistoricoSiniestros de la Secretaria de Movilidad de Bogota via ArcGIS REST API.
URL Base: https://services2.arcgis.com/NEwhEo9GGSHXcRXV/arcgis/rest/services/HistoricoSiniestros/FeatureServer/0
"""

import os
import requests
import pandas as pd
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import RAW_DIR, SINIESTROS_FILE

URL = "https://services2.arcgis.com/NEwhEo9GGSHXcRXV/arcgis/rest/services/HistoricoSiniestros/FeatureServer/0/query"

def get_record_count() -> int:
    """Obtiene el total de registros en la capa."""
    try:
        resp = requests.get(URL, params={"where": "1=1", "returnCountOnly": "true", "f": "json"}, timeout=10)
        data = resp.json()
        return data.get("count", 0)
    except Exception as e:
        print(f"[SiniestrosDownloader] Error obteniendo conteo: {e}")
        return 0

def fetch_chunk(offset: int, limit: int) -> list:
    """Descarga un bloque de registros."""
    params = {
        "where": "1=1",
        "outFields": "*",
        "f": "json",
        "resultOffset": offset,
        "resultRecordCount": limit,
        "outSR": 4326  # EPSG 4326 (Lat/Lon)
    }
    try:
        resp = requests.get(URL, params=params, timeout=20)
        if resp.status_code == 200:
            data = resp.json()
            features = data.get("features", [])
            return [feat.get("attributes", {}) for feat in features]
    except Exception as e:
        print(f"[SiniestrosDownloader] Error en chunk {offset}: {e}")
    return []

def download_historical_data(force=False, ui_callback=None):
    """
    Descarga el dataset completo mediante paginacion concurrente.
    """
    os.makedirs(RAW_DIR, exist_ok=True)
    if os.path.exists(SINIESTROS_FILE) and not force:
        print("[SiniestrosDownloader] Archivo ya existe. Omitiendo descarga.")
        return True, "Archivo ya existe"

    total = get_record_count()
    if total == 0:
        return False, "No se pudo obtener el total de registros de la API"
    
    print(f"[SiniestrosDownloader] Iniciando descarga de {total:,} registros...")
    if ui_callback:
        ui_callback(f"Descargando histórico de {total:,} registros...")

    limit = 2000
    offsets = list(range(0, total, limit))
    all_records = []
    
    with ThreadPoolExecutor(max_workers=8) as executor:
        future_to_offset = {executor.submit(fetch_chunk, off, limit): off for off in offsets}
        
        for i, future in enumerate(as_completed(future_to_offset)):
            chunk_data = future.result()
            if chunk_data:
                all_records.extend(chunk_data)
            
            # Simple progress update
            if ui_callback and i % 5 == 0:
                pct = int((i / len(offsets)) * 100)
                ui_callback(f"Descargando... {pct}% ({len(all_records):,} / {total:,})")
    
    if not all_records:
        return False, "Fallo al descargar los datos."
    
    # Crear DataFrame
    df = pd.DataFrame(all_records)
    print(f"[SiniestrosDownloader] Descarga completada. {len(df):,} registros. Guardando en CSV...")
    if ui_callback:
        ui_callback("Guardando en archivo local...")
        
    df.to_csv(SINIESTROS_FILE, index=False, encoding="utf-8")
    return True, f"Descargados {len(df):,} registros exitosamente."

if __name__ == "__main__":
    download_historical_data(force=True)
