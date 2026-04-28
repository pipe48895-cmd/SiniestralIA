"""
Descargador robusto de capa UPZ/Localidades para Bogota.
Intenta 3 fuentes en cascada y genera capa sintetica como fallback final.
"""
import os, json, requests
import geopandas as gpd
import pandas as pd
from shapely.geometry import mapping
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import RAW_DIR

UPZ_OUTPUT = os.path.join(RAW_DIR, "upz_bogota.geojson")

# ──────────────────────────────────────────────────────────────────────────────
# FUENTE 1: ArcGIS REST de datos abiertos Bogota (Secretaria de Planeacion)
# ──────────────────────────────────────────────────────────────────────────────
ARCGIS_ENDPOINTS = [
    # Localidades (nivel superior a UPZ, siempre disponible)
    ("https://services6.arcgis.com/e3nh4HWVwFRSm3Wd/arcgis/rest/services/"
     "Localidades_Bogota/FeatureServer/0/query"
     "?where=1%3D1&outFields=*&outSR=4326&f=geojson",
     "localidad"),
    # Catastro Distrital - Localidades
    ("http://serviciosgis.catastrobogota.gov.co/arcgis/rest/services/"
     "social/localidades/MapServer/0/query"
     "?where=1%3D1&outFields=*&outSR=4326&f=geojson",
     "localidad"),
]

# ──────────────────────────────────────────────────────────────────────────────
# FUENTE 2: OSMnx - Localidades como barrios administrativos
# ──────────────────────────────────────────────────────────────────────────────
def _try_osmnx() -> gpd.GeoDataFrame:
    import osmnx as ox
    # Obtener barrios/distritos de Bogota desde OSM
    tags = {"boundary": "administrative", "admin_level": "9"}
    try:
        gdf = ox.features_from_place("Bogota, Colombia", tags=tags)
        gdf = gdf[gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
        gdf = gdf.reset_index(drop=True)
        # Normalizar columna de nombre
        for col in ["name", "nombre", "name:es", "official_name"]:
            if col in gdf.columns:
                gdf["nombre_upz"] = gdf[col]
                break
        else:
            gdf["nombre_upz"] = [f"Zona_{i}" for i in range(len(gdf))]
        gdf = gdf[["geometry", "nombre_upz"]].to_crs("EPSG:4326")
        return gdf if len(gdf) > 0 else None
    except Exception as e:
        print(f"[UPZ-Download] OSMnx fallo: {e}")
        return None


# ──────────────────────────────────────────────────────────────────────────────
# FUENTE 3: Sintético desde datos de siniestros (convex hull por localidad)
# ──────────────────────────────────────────────────────────────────────────────
LOCALIDADES_BOGOTA = {
    "Usaquen":       (4.7080, -74.0305),
    "Chapinero":     (4.6479, -74.0606),
    "Santa Fe":      (4.5950, -74.0745),
    "San Cristobal": (4.5680, -74.0900),
    "Usme":          (4.4770, -74.1325),
    "Tunjuelito":    (4.5750, -74.1335),
    "Bosa":          (4.6097, -74.1817),
    "Kennedy":       (4.6272, -74.1565),
    "Fontibon":      (4.6641, -74.1490),
    "Engativa":      (4.7086, -74.1138),
    "Suba":          (4.7445, -74.0849),
    "Barrios Unidos":(4.6685, -74.0890),
    "Teusaquillo":   (4.6467, -74.0930),
    "Los Martires":  (4.6090, -74.0935),
    "Antonio Narino":(4.5876, -74.1020),
    "Puente Aranda": (4.6197, -74.1228),
    "La Candelaria": (4.5960, -74.0750),
    "Rafael Uribe":  (4.5595, -74.1090),
    "Ciudad Bolivar":(4.5295, -74.1545),
    "Sumapaz":       (4.2000, -74.2000),
}

def _build_synthetic(siniestros_gdf=None) -> gpd.GeoDataFrame:
    """Crea GeoDataFrame con celdas hexagonales aprox. por localidad."""
    from shapely.geometry import box
    import numpy as np

    records = []
    radio = 0.025  # grados (~2.8 km)

    # Si tenemos datos reales, usar convex hull de los puntos por localidad
    if siniestros_gdf is not None:
        from config import COLS
        loc_col = COLS.get("localidad", "localidad")
        if loc_col in siniestros_gdf.columns:
            for loc, grp in siniestros_gdf.groupby(loc_col):
                if len(grp) >= 3:
                    hull = grp.geometry.unary_union.convex_hull.buffer(0.005)
                    records.append({"nombre_upz": str(loc), "geometry": hull})
                    continue
                # Si pocos puntos, usar bounding box
                center = LOCALIDADES_BOGOTA.get(str(loc), (4.711, -74.072))
                records.append({
                    "nombre_upz": str(loc),
                    "geometry": box(center[1]-radio, center[0]-radio,
                                   center[1]+radio, center[0]+radio)
                })

    if not records:
        for nombre, (lat, lon) in LOCALIDADES_BOGOTA.items():
            records.append({
                "nombre_upz": nombre,
                "geometry": box(lon-radio, lat-radio, lon+radio, lat+radio)
            })

    gdf = gpd.GeoDataFrame(records, crs="EPSG:4326")
    print(f"[UPZ-Download] Capa sintetica generada: {len(gdf)} zonas")
    return gdf


# ──────────────────────────────────────────────────────────────────────────────
# FUNCION PRINCIPAL
# ──────────────────────────────────────────────────────────────────────────────
def download_upz(siniestros_gdf=None, force_refresh: bool = False) -> tuple:
    """
    Descarga o genera la capa UPZ/Localidades de Bogota.
    Retorna: (exito: bool, mensaje: str)
    """
    if os.path.exists(UPZ_OUTPUT) and not force_refresh:
        return True, f"Capa ya existe: {UPZ_OUTPUT}"

    os.makedirs(RAW_DIR, exist_ok=True)

    # -- Intento 1: ArcGIS REST --
    for url, name_field in ARCGIS_ENDPOINTS:
        try:
            print(f"[UPZ-Download] Intentando: {url[:60]}...")
            r = requests.get(url, timeout=20)
            r.raise_for_status()
            data = r.json()
            if "features" in data and len(data["features"]) > 0:
                gdf = gpd.GeoDataFrame.from_features(data["features"], crs="EPSG:4326")
                # Normalizar nombre
                for col in ["nombre", "name", "NOMBRE", "LocNombre", "NOMBRE_LOC", name_field]:
                    if col in gdf.columns:
                        gdf["nombre_upz"] = gdf[col].astype(str).str.title()
                        break
                else:
                    gdf["nombre_upz"] = [f"Zona_{i}" for i in range(len(gdf))]
                gdf = gdf[["geometry", "nombre_upz"]]
                gdf.to_file(UPZ_OUTPUT, driver="GeoJSON")
                return True, f"OK via ArcGIS REST: {len(gdf)} zonas descargadas"
        except Exception as e:
            print(f"[UPZ-Download] ArcGIS fallo: {e}")
            continue

    # -- Intento 2: OSMnx --
    print("[UPZ-Download] Intentando via OSMnx...")
    gdf_osm = _try_osmnx()
    if gdf_osm is not None and len(gdf_osm) > 0:
        gdf_osm.to_file(UPZ_OUTPUT, driver="GeoJSON")
        return True, f"OK via OSM: {len(gdf_osm)} zonas descargadas"

    # -- Intento 3: Sintético (siempre funciona) --
    print("[UPZ-Download] Usando capa sintetica de respaldo...")
    gdf_syn = _build_synthetic(siniestros_gdf)
    gdf_syn.to_file(UPZ_OUTPUT, driver="GeoJSON")
    return True, (f"Capa sintetica generada con {len(gdf_syn)} localidades. "
                  f"Para mayor precision, descarga el shapefile oficial de "
                  f"https://datosabiertos.bogota.gov.co y copialo como "
                  f"data/raw/upz_bogota.geojson")
