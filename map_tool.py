# -*- coding: utf-8 -*-
"""
MapTool V4: mapas dinámicos rápidos y alineados con la evidencia.

Cambios V4:
- Soluciona "Object of type Timestamp is not JSON serializable".
- Prioriza Sector Catastral / Localidad. UPZ no se usa para el mapa.
- Renderiza mapa rápido por defecto: top sectores + heatmap muestreado + puntos representativos.
- Evita dibujar miles de puntos/capas auxiliares si no aportan a la respuesta.
"""
from __future__ import annotations

import json
import os
import html as html_lib
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import geopandas as gpd
import folium
from folium.plugins import HeatMap, MarkerCluster

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import MAPS_OUTPUT, BOGOTA_LAT, BOGOTA_LON, COLS
from tools.spatial_context import first_col, norm_text

os.makedirs(MAPS_OUTPUT, exist_ok=True)

GRAVEDAD_COLORS = {
    "muerto": "#EF4444",
    "fallecido": "#EF4444",
    "fatal": "#EF4444",
    "herido": "#F59E0B",
    "lesionado": "#F59E0B",
    "solo danos": "#3B82F6",
    "solo daños": "#3B82F6",
}

# Límites de rendimiento. El cálculo estadístico usa todos los datos filtrados;
# estos límites sólo aplican a lo que se dibuja en el HTML del mapa.
FAST_LIMITS = {
    # V5: límites más bajos para que el mapa abra rápido en exposición.
    # El análisis estadístico NO se reduce; sólo se limita lo que se dibuja.
    "points": 260,
    "heat": 2500,
    "polygons": 35,
    "aux_points": 80,
    "vias": 120,
}
DETAIL_LIMITS = {
    "points": 1200,
    "heat": 9000,
    "polygons": 120,
    "aux_points": 250,
    "vias": 500,
}


def get_map_html(map_obj: folium.Map) -> str:
    return map_obj._repr_html_()


def _json_safe_value(value: Any) -> Any:
    """Convierte valores pandas/numpy/Timestamp a JSON serializable."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value if isinstance(value, (str, int, float, bool)) else str(value)




def _safe_text(value: Any, default: str = "N/D", max_len: int = 80) -> str:
    """Texto seguro para popups HTML."""
    value = _json_safe_value(value)
    if value is None or str(value).strip() == "":
        return default
    txt = str(value).strip()
    if len(txt) > max_len:
        txt = txt[: max_len - 1] + "…"
    return html_lib.escape(txt)


def _first_value(row: pd.Series, candidates: list[str], default: str = "N/D") -> Any:
    for c in candidates:
        if c in row.index:
            v = row.get(c)
            try:
                if pd.notna(v) and str(v).strip() != "":
                    return v
            except Exception:
                if v not in (None, ""):
                    return v
    return default


def _popup_table(title: str, rows: list[tuple[str, Any]], accent: str = "#2563EB") -> str:
    body = "".join(
        f"<tr><td style='padding:5px 8px;color:#64748B;font-weight:600;border-bottom:1px solid #E2E8F0'>{html_lib.escape(str(k))}</td>"
        f"<td style='padding:5px 8px;color:#0F172A;border-bottom:1px solid #E2E8F0'>{_safe_text(v, max_len=120)}</td></tr>"
        for k, v in rows
    )
    return f"""
    <div style='font-family:Inter,Arial,sans-serif;font-size:12px;min-width:250px;max-width:330px;background:#FFFFFF;color:#0F172A;border-radius:10px;overflow:hidden;border:1px solid #CBD5E1;box-shadow:0 8px 24px rgba(15,23,42,.20)'>
      <div style='background:{accent};color:#FFFFFF;padding:8px 10px;font-weight:800'>{html_lib.escape(str(title))}</div>
      <table style='border-collapse:collapse;width:100%'>{body}</table>
      <div style='padding:6px 8px;background:#F8FAFC;color:#64748B;font-size:10px'>Click sobre otros puntos o sectores para comparar.</div>
    </div>
    """.replace("\n", "")

def _geojson(gdf: gpd.GeoDataFrame, columns: Optional[list[str]] = None) -> dict:
    """GeoJSON seguro para folium. Evita Timestamp/no JSON serializable."""
    if gdf is None or gdf.empty:
        return {"type": "FeatureCollection", "features": []}
    g = gdf.copy()
    if columns:
        keep = [c for c in columns if c in g.columns]
        if "geometry" not in keep:
            keep.append("geometry")
        g = g[keep]
    for c in g.columns:
        if c == "geometry":
            continue
        g[c] = g[c].map(_json_safe_value)
    # to_json suele ser más seguro que __geo_interface__ cuando existen tipos pandas.
    return json.loads(g.to_json())


def _safe_4326(gdf: Optional[gpd.GeoDataFrame]) -> Optional[gpd.GeoDataFrame]:
    if gdf is None or getattr(gdf, "empty", True):
        return gdf
    out = gdf.copy()
    if out.crs is None:
        out = out.set_crs(epsg=4326, allow_override=True)
    elif out.crs.to_epsg() != 4326:
        out = out.to_crs(epsg=4326)
    return out


def _base_map(title: str, gdf_for_bounds: Optional[gpd.GeoDataFrame] = None) -> folium.Map:
    m = folium.Map(
        location=[BOGOTA_LAT, BOGOTA_LON],
        zoom_start=11,
        tiles=None,
        prefer_canvas=True,
        control_scale=True,
    )
    folium.TileLayer(
        tiles="https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
        attr="&copy; OpenStreetMap contributors &copy; CARTO",
        name="CartoDB Dark",
        overlay=False,
        control=True,
    ).add_to(m)

    g = _safe_4326(gdf_for_bounds)
    if g is not None and not g.empty:
        try:
            bounds = g.total_bounds
            if all(pd.notna(bounds)):
                m.fit_bounds([[bounds[1], bounds[0]], [bounds[3], bounds[2]]], padding=[30, 30])
        except Exception:
            pass

    title_html = f"""
    <div style='position:fixed;top:15px;left:50%;transform:translateX(-50%);
    background:rgba(15,23,42,0.96);color:#F8FAFC;padding:10px 24px;border-radius:12px;
    font-family:Inter,Arial,sans-serif;font-size:14px;font-weight:700;z-index:9999;
    border:1px solid rgba(59,130,246,.5);box-shadow:0 4px 18px rgba(0,0,0,.45)'>
    📍 {title}
    </div>"""
    m.get_root().html.add_child(folium.Element(title_html))
    return m


def _legend(m: folium.Map, title: str, items: Dict[str, str], note: str = ""):
    rows = "".join(
        f"<div style='display:flex;align-items:center;gap:8px;margin:6px 0'>"
        f"<span style='width:13px;height:13px;border-radius:50%;display:inline-block;background:{color};border:1px solid rgba(255,255,255,.45)'></span>"
        f"<span>{label}</span></div>"
        for label, color in items.items()
    )
    note_html = f"<div style='font-size:10px;color:#94A3B8;margin-top:8px'>{note}</div>" if note else ""
    html = f"""
    <div style='position:fixed;bottom:28px;right:28px;background:rgba(15,23,42,.97);
    color:#E2E8F0;padding:14px 18px;border-radius:14px;font-family:Inter,Arial,sans-serif;
    z-index:9999;min-width:230px;border:1px solid rgba(96,165,250,.45);
    box-shadow:0 10px 30px rgba(0,0,0,.45);font-size:12px'>
      <b style='font-size:13px;color:#F8FAFC'>{title}</b>
      <div style='height:1px;background:rgba(96,165,250,.45);margin:8px 0'></div>
      {rows}
      {note_html}
    </div>"""
    m.get_root().html.add_child(folium.Element(html))


def _color_by_gravity(row: pd.Series) -> str:
    grav_col = COLS.get("gravedad", "gravedad")
    txt = norm_text(row.get(grav_col, row.get("gravedad", "")))
    for key, color in GRAVEDAD_COLORS.items():
        if key in txt:
            return color
    return "#60A5FA"


def _add_heatmap(m: folium.Map, gdf: gpd.GeoDataFrame, name: str = "Densidad de siniestros", max_points: int = 4500):
    g = _safe_4326(gdf)
    if g is None or g.empty:
        return
    if len(g) > max_points:
        g = g.sample(max_points, random_state=7)
    heat_data = []
    for _, row in g.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        try:
            weight = float(row.get("gravedad_num", 1) or 1)
            heat_data.append([float(geom.y), float(geom.x), weight])
        except Exception:
            continue
    if heat_data:
        HeatMap(
            heat_data,
            radius=15,
            blur=20,
            max_zoom=14,
            name=f"{name} ({len(heat_data):,} puntos muestreados)",
            gradient={0.25: "#3B82F6", 0.55: "#F59E0B", 0.80: "#EF4444", 1.0: "#7F1D1D"},
        ).add_to(m)


def _popup_html(row: pd.Series) -> str:
    """Popup enriquecido para cada siniestro dibujado."""
    tipo_col = COLS.get("tipo", "tipo")
    grav_col = COLS.get("gravedad", "gravedad")
    vic_col = COLS.get("victima", "victima")
    fecha_col = COLS.get("fecha", "fecha")
    hora_col = COLS.get("hora", "hora")

    grav = _first_value(row, [grav_col, "gravedad", "GRAVEDAD", "CLASE_ACC"], "N/D")
    tipo = _first_value(row, [tipo_col, "tipo", "TIPO_ACCIDENTE", "CLASE_ACC", "CHOQUE_CON"], "N/D")
    vic = _first_value(row, [vic_col, "victima", "actor_vial", "ACTOR_VIAL", "CONDICION"], "N/D")
    fecha = _first_value(row, [fecha_col, "fecha", "FECHA", "FECHA_OCURRENCIA_ACC"], "N/D")
    try:
        fecha = fecha.strftime("%Y-%m-%d") if hasattr(fecha, "strftime") else str(fecha).split()[0]
    except Exception:
        fecha = str(fecha)
    hora = _first_value(row, [hora_col, "hora", "HORA", "HORA_OCURRENCIA_ACC"], "N/D")
    codigo = _first_value(row, ["CODIGO_ACCIDENTE", "CODIGO_ACC", "codigo_accidente", "codigo_acc"], "N/D")
    zona = _first_value(row, ["zona_sector", "sector_catastral", "SCaNombre", "LOCALIDAD", "localidad"], "N/D")
    clima = _first_value(row, ["condicion_climatica", "clima", "weather", "precipitacion_categoria", "lluvia"], "N/D")
    temp = _first_value(row, ["temperatura", "temperatura_c", "temp_c", "TAVG", "tavg"], "N/D")
    lluvia = _first_value(row, ["precipitacion", "precipitacion_mm", "rain", "prcp", "PRCP"], "N/D")

    color = _color_by_gravity(row)
    rows = [
        ("Código", codigo),
        ("Gravedad", grav),
        ("Tipo", tipo),
        ("Actor vial", vic),
        ("Fecha / hora", f"{fecha} {hora}"),
        ("Sector / localidad", zona),
    ]
    if str(clima) != "N/D" or str(temp) != "N/D" or str(lluvia) != "N/D":
        rows.extend([("Clima", clima), ("Temperatura", temp), ("Precipitación", lluvia)])
    return _popup_table("Detalle del siniestro", rows, accent=color)

def _add_points(m: folium.Map, gdf: gpd.GeoDataFrame, name: str = "Siniestros filtrados", limit: int = 450, clustered: bool = False):
    g = _safe_4326(gdf)
    if g is None or g.empty:
        return
    plot = g.sample(min(limit, len(g)), random_state=7) if len(g) > limit else g
    layer_name = f"{name} ({len(plot):,} visibles de {len(g):,})"
    layer = MarkerCluster(name=layer_name).add_to(m) if clustered else folium.FeatureGroup(name=layer_name).add_to(m)
    for _, row in plot.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        color = _color_by_gravity(row)
        try:
            folium.CircleMarker(
                location=[float(geom.y), float(geom.x)],
                radius=4,
                color=color,
                fill=True,
                fill_opacity=.78,
                weight=1,
                popup=folium.Popup(_popup_html(row), max_width=290),
                tooltip="Ver siniestro",
            ).add_to(layer)
        except Exception:
            continue


def _detect_poly_name(poly: gpd.GeoDataFrame, spatial_unit: str) -> str:
    if spatial_unit == "sector":
        col = first_col(poly, ["zona_sector", "nombre_sector", "scanombre", "sca_nombre", "sector", "nombre", "nom_sector"])
    else:
        col = first_col(poly, ["localidad", "nombre_localidad", "nombre", "name"])
    return col or [c for c in poly.columns if c != "geometry"][0]


def _add_choropleth(
    m: folium.Map,
    points: gpd.GeoDataFrame,
    poly: Optional[gpd.GeoDataFrame],
    spatial_unit: str,
    priority_df: Optional[pd.DataFrame] = None,
    group_col: Optional[str] = None,
    name: str = "Riesgo por zona",
    max_polygons: int = 60,
):
    if poly is None or getattr(poly, "empty", True) or points is None or points.empty:
        return
    try:
        p = _safe_4326(poly)
        pts = _safe_4326(points).to_crs(p.crs)
        name_col = _detect_poly_name(p, spatial_unit)

        if priority_df is not None and group_col and group_col in priority_df.columns and "score_po" in priority_df.columns:
            risk = priority_df[[group_col, "score_po", "n_accidentes", "gravedad_media"]].rename(
                columns={group_col: name_col, "score_po": "score"}
            )
        else:
            joined = gpd.sjoin(pts, p[[name_col, "geometry"]], how="left", predicate="within")
            risk = (
                joined.groupby(name_col)
                .agg(n_accidentes=("gravedad_num", "count"), gravedad_media=("gravedad_num", "mean"))
                .reset_index()
            )
            risk["score"] = (
                (risk["n_accidentes"] / max(float(risk["n_accidentes"].max()), 1.0)) * .65
                + (risk["gravedad_media"] / 3) * .35
            )

        risk = risk.dropna(subset=[name_col]).copy()
        if risk.empty:
            return
        risk = risk.sort_values(["score", "n_accidentes"], ascending=False).head(max_polygons)

        poly_risk = p[[name_col, "geometry"]].merge(risk, on=name_col, how="inner")
        poly_risk["score"] = pd.to_numeric(poly_risk["score"], errors="coerce").fillna(0)
        poly_risk["n_accidentes"] = pd.to_numeric(poly_risk["n_accidentes"], errors="coerce").fillna(0).astype(int)
        poly_risk["gravedad_media"] = pd.to_numeric(poly_risk["gravedad_media"], errors="coerce").fillna(0).round(2)
        poly_risk["score"] = poly_risk["score"].round(3)
        try:
            poly_risk["geometry"] = poly_risk.geometry.simplify(0.00008, preserve_topology=True)
        except Exception:
            pass

        safe_cols = [name_col, "score", "n_accidentes", "gravedad_media", "geometry"]
        gj = _geojson(poly_risk, safe_cols)

        folium.Choropleth(
            geo_data=gj,
            name=name,
            data=poly_risk[[name_col, "score"]],
            columns=[name_col, "score"],
            key_on=f"feature.properties.{name_col}",
            fill_color="YlOrRd",
            fill_opacity=.68,
            line_opacity=.25,
            legend_name="Score territorial",
        ).add_to(m)
        folium.GeoJson(
            gj,
            name=f"Detalle {spatial_unit}",
            style_function=lambda feature: {
                "fillColor": "transparent",
                "color": "#DBEAFE",
                "weight": 1.2,
                "fillOpacity": 0.02,
            },
            highlight_function=lambda feature: {
                "fillColor": "#60A5FA",
                "color": "#FFFFFF",
                "weight": 2.4,
                "fillOpacity": 0.22,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=[name_col, "n_accidentes", "score"],
                aliases=["Sector:", "Siniestros:", "Score:"],
                sticky=True,
            ),
            popup=folium.GeoJsonPopup(
                fields=[name_col, "n_accidentes", "score", "gravedad_media"],
                aliases=["Sector catastral", "Siniestros", "Score territorial", "Gravedad media"],
                localize=True,
                labels=True,
                style=(
                    "background-color:white;color:#0F172A;font-family:Inter,Arial,sans-serif;"
                    "font-size:12px;border-radius:8px;box-shadow:0 8px 24px rgba(15,23,42,.18);"
                ),
            ),
        ).add_to(m)
    except Exception as exc:
        print(f"[Map] No se pudo agregar coroplético: {exc}")


def _filter_near_points(points: gpd.GeoDataFrame, layer: gpd.GeoDataFrame, distance_m: int, limit: int) -> gpd.GeoDataFrame:
    if points is None or points.empty or layer is None or layer.empty:
        return layer.iloc[0:0] if layer is not None else layer
    try:
        pts = _safe_4326(points)
        if len(pts) > 2500:
            pts = pts.sample(2500, random_state=7)
        pts_proj = pts.to_crs(epsg=32618)
        lyr = _safe_4326(layer).to_crs(epsg=32618)
        minx, miny, maxx, maxy = pts_proj.total_bounds
        try:
            from shapely.geometry import box
            bbox = box(minx - distance_m, miny - distance_m, maxx + distance_m, maxy + distance_m)
            lyr = lyr[lyr.intersects(bbox)]
        except Exception:
            pass
        if lyr.empty:
            return _safe_4326(layer.iloc[0:0])
        joined = gpd.sjoin_nearest(lyr, pts_proj[["geometry"]], how="inner", max_distance=distance_m)
        if joined.empty:
            return _safe_4326(layer.iloc[0:0])
        return _safe_4326(joined.drop_duplicates().head(limit))
    except Exception:
        return _safe_4326(layer.head(limit))


def _add_aux_points(
    m: folium.Map,
    points: gpd.GeoDataFrame,
    layer: Optional[gpd.GeoDataFrame],
    label: str,
    color: str,
    icon: str,
    distance_m: int,
    limit: int = 120,
):
    if layer is None or getattr(layer, "empty", True):
        return
    near = _filter_near_points(points, layer, distance_m, limit)
    if near is None or near.empty:
        return
    plot = near.head(limit)
    group = folium.FeatureGroup(name=f"{label} cercanos ({len(plot):,})").add_to(m)
    name_col = first_col(plot, ["name", "nombre", "ubicacion", "direccion", "tipo", "poi_type", "amenity"])
    for _, row in plot.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        txt = str(row.get(name_col, label)) if name_col else label
        try:
            folium.Marker(
                location=[float(geom.y), float(geom.x)],
                icon=folium.Icon(color="lightgray", icon_color=color, icon=icon, prefix="fa"),
                popup=folium.Popup(
                    _popup_table(label, [("Nombre / tipo", txt)], accent=color),
                    max_width=290,
                ),
                tooltip=f"{label}: {txt}",
            ).add_to(group)
        except Exception:
            continue


def _add_vias(m: folium.Map, points: gpd.GeoDataFrame, vias_gdf: Optional[gpd.GeoDataFrame], distance_m: int = 60, limit: int = 200):
    if vias_gdf is None or getattr(vias_gdf, "empty", True) or points is None or points.empty:
        return
    try:
        near = _filter_near_points(points, vias_gdf, distance_m, limit)
        if near is None or near.empty:
            return
        name_col = first_col(near, ["nombre_via", "nom_via", "via", "nombre", "name"])
        cols = [c for c in [name_col, "geometry"] if c]
        gj = _geojson(near, cols)
        tooltip = folium.GeoJsonTooltip(fields=[name_col], aliases=["Vía:"]) if name_col else None
        folium.GeoJson(
            gj,
            name=f"Vías cercanas ({len(near):,})",
            style_function=lambda _: {"color": "#FBBF24", "weight": 3, "opacity": .75},
            tooltip=tooltip,
        ).add_to(m)
    except Exception as exc:
        print(f"[Map] No se pudieron agregar vías: {exc}")


def build_map_for_intent(
    intent: str,
    gdf_siniestros: gpd.GeoDataFrame,
    gdf_poly=None,
    pois_gdf=None,
    camaras_gdf=None,
    semaforos_gdf=None,
    demografia_df=None,
    vias_gdf=None,
    title: str = None,
    stats: dict = None,
    priority_df: Optional[pd.DataFrame] = None,
    group_col: Optional[str] = None,
    spatial_unit: str = "sector",
    map_kind: str = None,
    fast_mode: bool = True,
) -> folium.Map:
    """Dispatcher cartográfico dinámico y rápido."""
    intent = (intent or "risk").lower()
    stats = stats or {}
    plan = stats.get("analysis_plan", {}) or {}
    required = set(plan.get("required_layers") or [])
    map_kind = map_kind or plan.get("map_kind") or "heat_points"
    spatial_unit = spatial_unit or plan.get("spatial_unit") or "sector"
    if spatial_unit == "upz":
        spatial_unit = "sector"
    title = title or "Mapa de siniestralidad"

    limits = FAST_LIMITS if fast_mode else DETAIL_LIMITS

    m = _base_map(title, gdf_for_bounds=gdf_siniestros if gdf_siniestros is not None and not gdf_siniestros.empty else gdf_poly)

    if gdf_siniestros is None or gdf_siniestros.empty:
        _legend(m, "Leyenda", {"Sin datos filtrados": "#94A3B8"})
        return m

    if map_kind in ["choropleth_priority", "choropleth_heat_points"] or intent == "priority":
        _add_choropleth(
            m,
            gdf_siniestros,
            gdf_poly,
            spatial_unit,
            priority_df=priority_df,
            group_col=group_col,
            name="Priorización" if intent == "priority" else "Riesgo por sector",
            max_polygons=limits["polygons"],
        )

    _add_heatmap(m, gdf_siniestros, name="Densidad calculada", max_points=limits["heat"])
    _add_points(m, gdf_siniestros, name="Siniestros usados", limit=limits["points"], clustered=not fast_mode)

    if "malla_vial" in required:
        _add_vias(m, gdf_siniestros, vias_gdf, limit=limits["vias"])
    if "poi" in required:
        _add_aux_points(m, gdf_siniestros, pois_gdf, "POI", "#22C55E", "map-marker", 140, limit=limits["aux_points"])
    if "camaras_salvavidas" in required:
        _add_aux_points(m, gdf_siniestros, camaras_gdf, "Cámara salvavidas", "#EF4444", "video-camera", 120, limit=limits["aux_points"])
    if "red_semaforica" in required:
        _add_aux_points(m, gdf_siniestros, semaforos_gdf, "Semáforo", "#10B981", "circle", 90, limit=limits["aux_points"])

    items = {
        "Sector catastral priorizado": "#B91C1C",
        "Densidad de siniestros": "#F59E0B",
        "Fatal": "#EF4444",
        "Herido": "#F59E0B",
        "Solo daños / otros": "#3B82F6",
    }
    if "malla_vial" in required:
        items["Vías cercanas"] = "#FBBF24"
    if "poi" in required:
        items["POI cercanos"] = "#22C55E"
    if "camaras_salvavidas" in required:
        items["Cámaras"] = "#EF4444"
    if "red_semaforica" in required:
        items["Semáforos"] = "#10B981"

    note = "Mapa rápido: sectores con popup + puntos representativos. Los cálculos usan todos los registros filtrados."
    if not fast_mode:
        note = "Mapa detallado: muestra más puntos/capas, puede tardar más."
    _legend(m, "Leyenda del análisis", items, note=note)
    folium.LayerControl(collapsed=True).add_to(m)
    return m


# Compatibilidad con funciones antiguas usadas en algunas pruebas.
def create_heatmap(gdf: gpd.GeoDataFrame, output_name: str = "heatmap_riesgo.html", title: str = "Mapa de Calor") -> str:
    m = build_map_for_intent("risk", gdf, title=title)
    out = os.path.join(MAPS_OUTPUT, output_name)
    m.save(out)
    return out


def create_cluster_map(gdf: gpd.GeoDataFrame, output_name: str = "clusters_siniestros.html", title: str = "Clusters") -> str:
    m = build_map_for_intent("risk", gdf, title=title, map_kind="heat_points", fast_mode=False)
    out = os.path.join(MAPS_OUTPUT, output_name)
    m.save(out)
    return out


def create_vulnerability_map(gdf: gpd.GeoDataFrame, output_name: str = "poblacion_vulnerable.html", title: str = "Población vulnerable") -> str:
    m = build_map_for_intent("vulnerable", gdf, title=title)
    out = os.path.join(MAPS_OUTPUT, output_name)
    m.save(out)
    return out
