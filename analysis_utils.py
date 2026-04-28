import pandas as pd
import geopandas as gpd
import os

def get_weather_stats(gdf):
    """Obtiene correlación climática si hay datos."""
    try:
        from tools.weather_historical import get_cached_weather
        _, stats = get_cached_weather(gdf)
        return stats
    except Exception:
        return {}

def get_top_vias_accidentes(sin_gdf):
    """Realiza un spatial join rápido para encontrar las vías con más accidentes."""
    try:
        from tools.vias_downloader import load_malla_vial
        vias = load_malla_vial()
        if vias is None or vias.empty: return []
        nom_col = "nombre_via" if "nombre_via" in vias.columns else "MIVI_NOMBRE_VIA"
        # Optimización: usar geometría UTM pre-calculada si existe
        if "geometry_utm" in sin_gdf.columns:
            sin_utm = gpd.GeoDataFrame(sin_gdf, geometry="geometry_utm", crs="EPSG:32618")
        else:
            sin_utm = sin_gdf.to_crs(epsg=32618)
            
        vias_utm = vias.to_crs(epsg=32618)
        joined = gpd.sjoin_nearest(sin_utm, vias_utm, max_distance=50, distance_col="dist_via")
        top = joined[nom_col].value_counts().head(5)
        return [{"via": k, "accidentes": v} for k, v in top.items()]
    except Exception: return []

def get_top_sectors(sin_gdf, sectors_gdf):
    """Cruza siniestros con sectores catastrales. Usa sjoin_nearest si falla sjoin."""
    try:
        if sectors_gdf is None or sectors_gdf.empty: return []
        
        name_col = None
        for c in ["SCANOMBRE", "nombre_sector", "sector", "sc_nombre"]:
            if c in sectors_gdf.columns:
                name_col = c
                break
        if not name_col: return []

        # Join espacial (dentro)
        pts = sin_gdf.to_crs(sectors_gdf.crs)
        joined = gpd.sjoin(pts, sectors_gdf[["geometry", name_col]], how="left", predicate="within")
        
        # Fallback: los que quedaron sin sector, buscar el más cercano (max 100m)
        missing = joined[joined[name_col].isna()]
        if not missing.empty:
            pts_missing = sin_gdf.loc[missing.index].to_crs(sectors_gdf.crs)
            nearest = gpd.sjoin_nearest(pts_missing, sectors_gdf[["geometry", name_col]], max_distance=100)
            if not nearest.empty:
                # Actualizar el joined original
                joined.update(nearest[[name_col]])

        top = joined[name_col].value_counts().head(5)
        return [{"sector": k, "accidentes": int(v), "column": name_col} for k, v in top.items()]
    except Exception: return []

def get_poi_proximity_stats(sin_gdf, pois_gdf):
    """Identifica si los accidentes ocurren cerca de infraestructura (100m)."""
    try:
        if pois_gdf is None or pois_gdf.empty: return {}
        
        if "geometry_utm" in sin_gdf.columns:
            sin_utm = gpd.GeoDataFrame(sin_gdf, geometry="geometry_utm", crs="EPSG:32618")
        else:
            sin_utm = sin_gdf.to_crs(epsg=32618)
            
        pois_utm = pois_gdf.to_crs(epsg=32618)
        
        # Buffer de 100m para capturar contexto urbano relevante
        joined = gpd.sjoin_nearest(sin_utm, pois_utm[["geometry", "poi_type"]], max_distance=100)
        
        stats = joined["poi_type"].value_counts().to_dict()
        return stats
    except Exception: return {}
