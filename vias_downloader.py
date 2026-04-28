"""
Descargador de Malla Vial Integral de Bogota desde IDECA.
Fuente: https://www.ideca.gov.co/recursos/mapas/malla-vial-integral-bogota-dc
"""
import os, json, requests, time
import geopandas as gpd
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import RAW_DIR

VIAS_OUTPUT = os.path.join(RAW_DIR, "malla_vial_bogota.geojson")

# Endpoint REST de IDECA/Catastro Bogota
REST_URL = ("https://serviciosgis.catastrobogota.gov.co/arcgis/rest/services/"
            "Mapa_Referencia/Mapa_Referencia/MapServer/10/query")

# GeoJSON directo de datos abiertos SDM (backup)
GEOJSON_URL = ("https://datos-abiertos-sdm-movilidadbogota.hub.arcgis.com/"
               "datasets/410346b4b17b4d7381cf1b3c7cacdcab_0.geojson")


def download_malla_vial(force_refresh: bool = False, max_features: int = 5000) -> tuple:
    """
    Descarga la malla vial de Bogota. Retorna (exito, mensaje).
    Usa paginacion REST para no saturar el servidor.
    max_features: limite de features a descargar (la capa completa tiene ~150k).
    """
    if os.path.exists(VIAS_OUTPUT) and not force_refresh:
        return True, f"Malla vial ya existe: {VIAS_OUTPUT}"

    os.makedirs(RAW_DIR, exist_ok=True)

    # Intento 1: REST paginado (solo vias principales para no sobrecargar)
    try:
        print("[MallaVial] Descargando via REST paginado...")
        all_features = []
        offset = 0
        batch = 1000

        while offset < max_features:
            params = {
                "where": "MIVI_CLASE IN (1, 2, 3)",  # 1=Arterial ppal, 2=Arterial compl, 3=Intermedia
                "outFields": "MIVI_CLASE,MIVI_NOMBRE_VIA,MIVI_TIPO_VIA,MIVI_SENTIDO",
                "outSR": "4326",
                "f": "geojson",
                "resultOffset": offset,
                "resultRecordCount": batch,
            }
            r = requests.get(REST_URL, params=params, timeout=30)
            r.raise_for_status()
            data = r.json()

            features = data.get("features", [])
            if not features:
                break
            all_features.extend(features)
            offset += batch
            print(f"  ... {len(all_features)} segmentos descargados")
            time.sleep(0.3)  # No saturar el servidor

        if all_features:
            geojson = {"type": "FeatureCollection", "features": all_features}
            gdf = gpd.GeoDataFrame.from_features(geojson, crs="EPSG:4326")

            # Normalizar columnas
            col_map = {
                "MIVI_CLASE": "clase_via",
                "MIVI_NOMBRE_VIA": "nombre_via",
                "MIVI_TIPO_VIA": "tipo_via",
                "MIVI_SENTIDO": "sentido",
            }
            for old, new in col_map.items():
                if old in gdf.columns:
                    gdf = gdf.rename(columns={old: new})

            # Clasificacion legible
            clase_map = {1: "Arterial Principal", 2: "Arterial Complementaria",
                         3: "Intermedia", 4: "Local", 5: "Peatonal"}
            if "clase_via" in gdf.columns:
                gdf["clase_via_nombre"] = gdf["clase_via"].map(clase_map).fillna("Otra")

            gdf.to_file(VIAS_OUTPUT, driver="GeoJSON")
            return True, f"OK: {len(gdf):,} segmentos viales descargados"

    except Exception as e:
        print(f"[MallaVial] REST fallo: {e}")

    # Intento 2: GeoJSON directo (archivo grande ~100MB, solo si REST falla)
    try:
        print("[MallaVial] Intentando GeoJSON directo...")
        r = requests.get(GEOJSON_URL, timeout=120, stream=True)
        r.raise_for_status()
        with open(VIAS_OUTPUT, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
        return True, "OK via GeoJSON directo (archivo completo)"
    except Exception as e:
        print(f"[MallaVial] GeoJSON directo fallo: {e}")

    return False, "No se pudo descargar la malla vial. Descarga manualmente desde ideca.gov.co"


def load_malla_vial() -> gpd.GeoDataFrame:
    """Carga la malla vial desde cache."""
    if os.path.exists(VIAS_OUTPUT):
        try:
            return gpd.read_file(VIAS_OUTPUT)
        except Exception:
            return None
    return None
