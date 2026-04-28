"""
Descargador de la capa Sector Catastral de Bogota.
Fuente: Datos Abiertos Bogota
"""
import os
import requests
import geopandas as gpd
import zipfile
import io
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import RAW_DIR

SECTOR_CATASTRAL_FILE = os.path.join(RAW_DIR, "sector_catastral.geojson")

URL_GEOJSON_ZIP = "https://datosabiertos.bogota.gov.co/dataset/6f5031cf-07d0-42c3-ba5c-4436eba0a2d9/resource/428a5f4e-b9d4-4d91-88a7-28fb404a08ab/download/sector.geojson.0326.zip"

def download_sector_catastral(force_refresh=False, ui_callback=None):
    os.makedirs(RAW_DIR, exist_ok=True)
    if os.path.exists(SECTOR_CATASTRAL_FILE) and not force_refresh:
        return True, "Capa de sector catastral ya existe."

    if ui_callback: ui_callback("Descargando Sector Catastral...")
    print(f"[SectorDownloader] Descargando desde {URL_GEOJSON_ZIP}")
    try:
        r = requests.get(URL_GEOJSON_ZIP, timeout=60)
        r.raise_for_status()
        
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            for filename in z.namelist():
                if filename.endswith(".geojson"):
                    with z.open(filename) as f:
                        gdf = gpd.read_file(f)
                        
                        # Guardar a disco
                        if gdf.crs is None or gdf.crs.to_epsg() != 4326:
                            gdf = gdf.to_crs("EPSG:4326")
                            
                        # Limpiar nombre para consistencia
                        if "SCANOMBRE" in gdf.columns:
                            gdf = gdf.rename(columns={"SCANOMBRE": "nombre_sector"})
                        
                        gdf.to_file(SECTOR_CATASTRAL_FILE, driver="GeoJSON")
                        if ui_callback: ui_callback("Sector Catastral descargado exitosamente.")
                        return True, f"OK: {len(gdf)} sectores descargados"
        return False, "No se encontro un geojson en el zip"
    except Exception as e:
        print(f"[SectorDownloader] Error: {e}")
        return False, f"Error descargando sector catastral: {str(e)}"

if __name__ == "__main__":
    download_sector_catastral(force_refresh=True)
