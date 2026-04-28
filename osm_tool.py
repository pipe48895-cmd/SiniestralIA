"""
Herramienta de Puntos de Interés (POI) — OpenStreetMap via OSMnx
Descarga colegios, hospitales, semáforos, paraderos, etc. alrededor de Bogotá.
"""
import os, json
import geopandas as gpd
import pandas as pd
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import PROCESSED_DIR, POI_TYPES

POI_CACHE_FILE = os.path.join(PROCESSED_DIR, "poi_bogota.geojson")

BOGOTA_PLACE = "Bogotá, Colombia"


def download_pois(force_refresh: bool = False) -> gpd.GeoDataFrame:
    """
    Descarga POI desde OpenStreetMap para Bogotá.
    Usa caché local para no repetir la descarga.
    """
    if os.path.exists(POI_CACHE_FILE) and not force_refresh:
        print("[POI] 📦 Cargando POI desde caché...")
        return gpd.read_file(POI_CACHE_FILE)

    try:
        import osmnx as ox
        print("[POI] 🌐 Descargando POI desde OpenStreetMap (puede tardar ~2 min)...")
        gdfs = []

        # Amenidades (colegios, hospitales, policía, etc.)
        for amenity in POI_TYPES.get("amenity", []):
            try:
                tags = {"amenity": amenity}
                gdf_temp = ox.features_from_place(BOGOTA_PLACE, tags=tags)
                gdf_temp["poi_type"] = amenity
                # Obtener centroide para polígonos
                gdf_temp = gdf_temp[["geometry", "poi_type", "name"]].copy()
                gdf_temp.geometry = gdf_temp.geometry.centroid
                gdfs.append(gdf_temp)
                print(f"  ✅ {amenity}: {len(gdf_temp)} registros")
            except Exception as e:
                print(f"  ⚠️  {amenity}: {e}")

        # Infraestructura vial (semáforos, cruces peatonales, paraderos)
        for hw_type in POI_TYPES.get("highway", []):
            try:
                tags = {"highway": hw_type}
                gdf_temp = ox.features_from_place(BOGOTA_PLACE, tags=tags)
                gdf_temp["poi_type"] = hw_type
                gdf_temp = gdf_temp[["geometry", "poi_type"]].copy()
                gdf_temp.geometry = gdf_temp.geometry.centroid
                gdfs.append(gdf_temp)
                print(f"  ✅ {hw_type}: {len(gdf_temp)} registros")
            except Exception as e:
                print(f"  ⚠️  {hw_type}: {e}")

        if gdfs:
            combined = pd.concat(gdfs, ignore_index=True)
            gdf = gpd.GeoDataFrame(combined, crs="EPSG:4326")
            os.makedirs(PROCESSED_DIR, exist_ok=True)
            gdf.to_file(POI_CACHE_FILE, driver="GeoJSON")
            print(f"[POI] ✅ Total POI guardados: {len(gdf):,}")
            return gdf
        else:
            return _empty_poi_gdf()

    except ImportError:
        print("[POI] ❌ OSMnx no está instalado. Ejecuta: pip install osmnx")
        return _empty_poi_gdf()
    except Exception as e:
        print(f"[POI] ❌ Error descargando POI: {e}")
        return _empty_poi_gdf()


def get_poi_density_near_accidents(accidents_gdf: gpd.GeoDataFrame,
                                    pois_gdf: gpd.GeoDataFrame,
                                    radius_m: float = 200) -> pd.DataFrame:
    """
    Para cada punto de accidente, cuenta cuántos POI hay en un radio dado.
    Retorna un DataFrame con columnas: poi_type, count.
    Útil para analizar si los accidentes ocurren cerca de colegios, semáforos, etc.
    """
    if pois_gdf is None or len(pois_gdf) == 0:
        return pd.DataFrame()

    # Proyectar a UTM para cálculo de distancias en metros
    acc_utm  = accidents_gdf.to_crs("EPSG:32618")
    poi_utm  = pois_gdf.to_crs("EPSG:32618")

    # Buffer alrededor de cada accidente
    acc_buf = acc_utm.copy()
    acc_buf.geometry = acc_utm.buffer(radius_m)

    joined = gpd.sjoin(poi_utm, acc_buf, how="inner", predicate="within")
    if "poi_type" in joined.columns:
        return joined.groupby("poi_type").size().reset_index(name="count_near_accidents")
    return pd.DataFrame()


def get_poi_summary_text(pois_gdf: gpd.GeoDataFrame) -> str:
    """Resumen textual de los POI disponibles para el LLM."""
    if pois_gdf is None or len(pois_gdf) == 0:
        return "No hay datos de puntos de interés disponibles."

    resumen = pois_gdf.groupby("poi_type").size().to_dict()
    lines = [f"  • {k}: {v:,}" for k, v in sorted(resumen.items(), key=lambda x: -x[1])]
    return "Puntos de interés cargados:\n" + "\n".join(lines)


def _empty_poi_gdf():
    return gpd.GeoDataFrame(columns=["geometry", "poi_type", "name"], crs="EPSG:4326")
