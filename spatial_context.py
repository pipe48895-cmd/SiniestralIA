# -*- coding: utf-8 -*-
"""
Cruces espaciales y contexto auxiliar para SiniestralIA.

Este módulo hace el trabajo geográfico que el LLM NO debe inventar:
- unir puntos de siniestros con sector catastral o localidad,
- resumir clima asociado por fecha,
- calcular proximidad a POI, cámaras, semáforos y vías,
- preparar evidencias para texto, tablas, gráficos y mapa.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, Optional, Tuple

import pandas as pd
import geopandas as gpd
from shapely.geometry import box


def norm_text(value: Any) -> str:
    txt = str(value or "").strip().lower()
    txt = "".join(c for c in unicodedata.normalize("NFD", txt) if unicodedata.category(c) != "Mn")
    txt = re.sub(r"\s+", " ", txt)
    return txt


def first_col(df: pd.DataFrame | gpd.GeoDataFrame | None, candidates: list[str]) -> Optional[str]:
    if df is None:
        return None
    lookup = {norm_text(c).replace(" ", "_"): c for c in df.columns}
    for c in candidates:
        key = norm_text(c).replace(" ", "_")
        if key in lookup:
            return lookup[key]
    # Búsqueda flexible por fragmento.
    for c in df.columns:
        cn = norm_text(c).replace(" ", "_")
        if any(norm_text(x).replace(" ", "_") in cn for x in candidates):
            return c
    return None


def _safe_to_4326(gdf: Optional[gpd.GeoDataFrame]) -> Optional[gpd.GeoDataFrame]:
    if gdf is None or getattr(gdf, "empty", True):
        return gdf
    out = gdf.copy()
    if out.crs is None:
        out = out.set_crs(epsg=4326, allow_override=True)
    elif out.crs.to_epsg() != 4326:
        out = out.to_crs(epsg=4326)
    return out


def _safe_project(gdf: Optional[gpd.GeoDataFrame], epsg: int = 32618) -> Optional[gpd.GeoDataFrame]:
    if gdf is None or getattr(gdf, "empty", True):
        return gdf
    gdf = _safe_to_4326(gdf)
    return gdf.to_crs(epsg=epsg)


def detect_polygon_name_col(poly: gpd.GeoDataFrame, preferred: str) -> Optional[str]:
    if poly is None or poly.empty:
        return None
    if preferred == "upz":
        return first_col(poly, ["nombre_upz", "upz", "nom_upz", "nomb_upz", "upz_nombre"])
    if preferred == "sector":
        return first_col(poly, ["nombre_sector", "scanombre", "sca_nombre", "sector", "nombre", "nom_sector"])
    return first_col(poly, ["nombre", "name", "localidad", "upz", "sector"])


def ensure_spatial_unit(gdf: gpd.GeoDataFrame,
                        plan: Dict[str, Any],
                        upz_gdf: Optional[gpd.GeoDataFrame] = None,
                        sector_gdf: Optional[gpd.GeoDataFrame] = None) -> Tuple[gpd.GeoDataFrame, Optional[str], Dict[str, Any]]:
    """Asegura una columna de agrupación espacial.

    V4:
    - Se prioriza Sector Catastral.
    - UPZ no se usa para análisis operativo.
    - Localidad queda como respaldo o como unidad explícita si el usuario la pide.
    """
    meta: Dict[str, Any] = {"spatial_join": None, "spatial_notes": []}
    if gdf is None or gdf.empty:
        return gdf, None, meta

    out = _safe_to_4326(gdf).copy()
    unit = plan.get("spatial_unit", "sector")
    if unit == "upz":
        unit = "sector"
        meta["spatial_notes"].append("La pregunta mencionó UPZ, pero se usó Sector Catastral por decisión del proyecto.")

    if unit == "localidad":
        loc_col = first_col(out, ["localidad", "nombre_localidad", "loc", "localidad_bogota"])
        if loc_col:
            return out, loc_col, meta
        unit = "sector"
        meta["spatial_notes"].append("No se encontró localidad en los siniestros; se usó Sector Catastral como respaldo.")

    # Sector catastral como unidad territorial principal.
    poly = _safe_to_4326(sector_gdf)
    name_col = detect_polygon_name_col(poly, "sector") if poly is not None else None
    new_col = "zona_sector"

    if poly is None or poly.empty or not name_col:
        loc_col = first_col(out, ["localidad", "nombre_localidad", "loc"])
        if loc_col:
            meta["spatial_notes"].append("No se pudo unir con Sector Catastral; se usó localidad.")
            return out, loc_col, meta
        return out, None, meta

    try:
        cols = [name_col, "geometry"]
        # Sólo se pasan las columnas necesarias para evitar joins pesados.
        joined = gpd.sjoin(out, poly[cols].rename(columns={name_col: new_col}), how="left", predicate="within")
        if "index_right" in joined.columns:
            joined = joined.drop(columns=["index_right"])
        matched = int(joined[new_col].notna().sum()) if new_col in joined.columns else 0
        meta["spatial_join"] = {"unit": "sector", "column": new_col, "matched": matched, "total": int(len(out))}
        if matched == 0:
            loc_col = first_col(out, ["localidad", "nombre_localidad", "loc"])
            if loc_col:
                meta["spatial_notes"].append("El cruce por sector no encontró coincidencias; se usó localidad para agrupar.")
                return out, loc_col, meta
        return joined, new_col, meta
    except Exception as exc:
        meta["spatial_notes"].append(f"No se pudo ejecutar join espacial con Sector Catastral: {exc}")
        loc_col = first_col(out, ["localidad", "nombre_localidad", "loc"])
        return out, loc_col, meta


def _layer_near_summary(points: gpd.GeoDataFrame,
                        layer: Optional[gpd.GeoDataFrame],
                        label: str,
                        distance_m: int,
                        type_candidates: list[str],
                        name_candidates: list[str]) -> Dict[str, Any]:
    """Resumen rápido de proximidad.

    Para que la respuesta no se demore varios minutos, se calcula sobre una muestra
    espacialmente razonable cuando el conjunto filtrado es muy grande. El mapa sigue
    mostrando una representación coherente, pero no intenta dibujar todos los objetos.
    """
    res = {"layer": label, "available": False, "used": False}
    if points is None or points.empty or layer is None or getattr(layer, "empty", True):
        return res
    try:
        max_points = 6000
        max_layer_features = 25000

        pts_raw = points
        if len(pts_raw) > max_points:
            pts_raw = pts_raw.sample(max_points, random_state=7)

        pts = _safe_project(pts_raw)
        lyr = _safe_project(layer)
        if pts is None or lyr is None or pts.empty or lyr.empty:
            return res

        # Recorte rápido de capa auxiliar al bounding box de los siniestros filtrados.
        minx, miny, maxx, maxy = pts.total_bounds
        bbox = box(minx - distance_m, miny - distance_m, maxx + distance_m, maxy + distance_m)
        try:
            lyr = lyr[lyr.intersects(bbox)]
        except Exception:
            pass
        if lyr.empty:
            res.update({"available": True, "used": False, "note": "No hay elementos cercanos dentro del recorte espacial."})
            return res
        if len(lyr) > max_layer_features:
            lyr = lyr.sample(max_layer_features, random_state=11)

        type_col = first_col(lyr, type_candidates)
        name_col = first_col(lyr, name_candidates)
        keep = ["geometry"] + [c for c in [type_col, name_col] if c]
        joined = gpd.sjoin_nearest(pts, lyr[keep], how="left", max_distance=distance_m, distance_col=f"dist_{label}_m")
        matched = joined[f"dist_{label}_m"].notna() if f"dist_{label}_m" in joined.columns else pd.Series(False, index=joined.index)
        matched_n = int(matched.sum())
        pct = round(matched_n / max(len(pts), 1) * 100, 1)
        res.update({
            "available": True,
            "used": True,
            "distance_m": distance_m,
            "siniestros_cercanos": matched_n,
            "porcentaje": pct,
            "muestra_usada": int(len(pts)),
            "nota_velocidad": "Proximidad calculada sobre muestra si la consulta supera 6.000 siniestros.",
        })
        if type_col and type_col in joined.columns:
            top = joined.loc[matched, type_col].dropna().astype(str).value_counts().head(8).to_dict()
            if top:
                res["top_tipos"] = top
        if name_col and name_col in joined.columns:
            top_names = joined.loc[matched, name_col].dropna().astype(str).value_counts().head(8).to_dict()
            if top_names:
                res["top_nombres"] = top_names
        return res
    except Exception as exc:
        res.update({"available": True, "used": False, "error": str(exc)})
        return res


def summarize_climate(gdf: gpd.GeoDataFrame, clima_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    res: Dict[str, Any] = {"available": False, "used": False}
    if gdf is None or gdf.empty:
        return res

    climate_cols = [c for c in gdf.columns if str(c).startswith("clima_")]
    if not climate_cols and clima_df is not None and not clima_df.empty:
        res.update({"available": True, "used": False, "note": "El archivo de clima existe, pero no se encontró una columna de fecha compatible en los siniestros filtrados."})
        return res
    if not climate_cols:
        return res

    res.update({"available": True, "used": True, "registros_con_clima": int(gdf[climate_cols].notna().any(axis=1).sum())})
    numeric_summary = {}
    categorical_summary = {}
    preferred_keywords = ["precip", "lluvia", "rain", "temp", "temperatura", "wind", "viento", "humedad", "humidity", "weather", "condicion"]
    selected_cols = [c for c in climate_cols if any(k in norm_text(c) for k in preferred_keywords)] or climate_cols[:8]

    for c in selected_cols[:10]:
        s = gdf[c]
        n = pd.to_numeric(s, errors="coerce")
        if n.notna().sum() >= max(3, len(gdf) * 0.05):
            numeric_summary[c] = {
                "promedio": round(float(n.mean()), 2),
                "min": round(float(n.min()), 2),
                "max": round(float(n.max()), 2),
                "con_dato": int(n.notna().sum()),
            }
        else:
            vc = s.dropna().astype(str).value_counts().head(5).to_dict()
            if vc:
                categorical_summary[c] = vc

    if numeric_summary:
        res["numericas"] = numeric_summary
    if categorical_summary:
        res["categoricas"] = categorical_summary
    return res


def build_context(points: gpd.GeoDataFrame,
                  plan: Dict[str, Any],
                  pois_gdf: Optional[gpd.GeoDataFrame] = None,
                  camaras_gdf: Optional[gpd.GeoDataFrame] = None,
                  semaforos_gdf: Optional[gpd.GeoDataFrame] = None,
                  vias_gdf: Optional[gpd.GeoDataFrame] = None,
                  clima_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """Calcula resúmenes auxiliares sólo para las capas requeridas por el plan."""
    required = set(plan.get("required_layers") or [])
    ctx: Dict[str, Any] = {"layers_used": ["siniestros"], "layers_available_but_not_used": [], "proximity": {}, "climate": {}}

    if "clima" in required:
        climate = summarize_climate(points, clima_df)
        ctx["climate"] = climate
        if climate.get("used"):
            ctx["layers_used"].append("clima")

    if "poi" in required:
        s = _layer_near_summary(points, pois_gdf, "poi", 120,
                                ["poi_type", "amenity", "highway", "tipo", "categoria", "clase"],
                                ["name", "nombre", "nom", "descripcion"])
        ctx["proximity"]["poi"] = s
        if s.get("used"):
            ctx["layers_used"].append("poi")

    if "camaras_salvavidas" in required:
        s = _layer_near_summary(points, camaras_gdf, "camaras", 100,
                                ["tipo", "clase", "categoria"],
                                ["nombre", "name", "ubicacion", "direccion"])
        ctx["proximity"]["camaras_salvavidas"] = s
        if s.get("used"):
            ctx["layers_used"].append("camaras_salvavidas")

    if "red_semaforica" in required:
        s = _layer_near_summary(points, semaforos_gdf, "semaforos", 70,
                                ["tipo", "clase", "estado"],
                                ["nombre", "name", "direccion", "ubicacion"])
        ctx["proximity"]["red_semaforica"] = s
        if s.get("used"):
            ctx["layers_used"].append("red_semaforica")

    if "malla_vial" in required:
        s = _layer_near_summary(points, vias_gdf, "vias", 45,
                                ["tipo_via", "tipo", "clase", "categoria"],
                                ["nombre_via", "nom_via", "via", "nombre", "name", "direccion"])
        ctx["proximity"]["malla_vial"] = s
        if s.get("used"):
            ctx["layers_used"].append("malla_vial")

    ctx["layers_used"] = list(dict.fromkeys(ctx["layers_used"]))
    return ctx


def context_to_text(ctx: Dict[str, Any]) -> str:
    """Texto corto para sumar evidencia auxiliar en la respuesta."""
    if not ctx:
        return ""
    parts = []
    climate = ctx.get("climate") or {}
    if climate.get("used"):
        nums = climate.get("numericas") or {}
        if nums:
            snippets = []
            for col, val in list(nums.items())[:3]:
                clean = str(col).replace("clima_", "")
                snippets.append(f"{clean}: promedio {val.get('promedio')}")
            parts.append("Clima asociado: " + "; ".join(snippets))
        else:
            parts.append(f"Clima asociado en {climate.get('registros_con_clima', 0)} registros.")

    prox = ctx.get("proximity") or {}
    for key, val in prox.items():
        if val.get("used"):
            label = val.get("layer", key)
            parts.append(f"{label}: {val.get('siniestros_cercanos', 0)} siniestros a ≤{val.get('distance_m')} m ({val.get('porcentaje')}%).")
    if not parts:
        return ""
    return " ".join(parts)
