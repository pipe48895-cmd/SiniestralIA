# -*- coding: utf-8 -*-
"""
EvidenceEngine: calcula la evidencia real que usa SiniestralIA.

Regla central: el modelo de IA puede redactar, pero NO inventar cálculos. Este motor:
1. Recibe la pregunta y el plan de análisis.
2. Filtra los siniestros.
3. Cruza UPZ/sector cuando corresponde.
4. Resume clima, vías, POI, cámaras y semáforos sólo si aportan a la pregunta.
5. Devuelve texto base, tablas, estadísticas y configuración del mapa.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Tuple

import pandas as pd
import geopandas as gpd

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import COLS, PRIORITY_WEIGHTS
from agents.query_planner import build_analysis_plan, detect_intent
from tools.spatial_context import ensure_spatial_unit, build_context, context_to_text, norm_text, first_col


AGENT_BY_INTENT = {
    "risk": "RiskAgent",
    "vulnerable": "PopulationAgent",
    "mitigation": "MitigationAgent",
    "priority": "PriorityAgent",
    "climate": "DataCrossAgent",
    "general": "DataCrossAgent",
}

VULNERABILITY_BASE_SCORE = {
    "peaton": 1.00,
    "peatón": 1.00,
    "ciclista": 0.90,
    "motociclista": 0.75,
    "moto": 0.75,
    "pasajero": 0.45,
    "conductor": 0.35,
}


def _norm_text(value: Any) -> str:
    txt = str(value).strip().lower()
    txt = "".join(c for c in unicodedata.normalize("NFD", txt) if unicodedata.category(c) != "Mn")
    return txt


def _safe_col(gdf: pd.DataFrame, preferred: str | None, alternatives: List[str] | None = None) -> str | None:
    alternatives = alternatives or []
    candidates = ([preferred] if preferred else []) + alternatives
    exact = {c: c for c in gdf.columns}
    normalized = {_norm_text(c).replace(" ", "_"): c for c in gdf.columns}
    for c in candidates:
        if not c:
            continue
        if c in exact:
            return exact[c]
        n = _norm_text(c).replace(" ", "_")
        if n in normalized:
            return normalized[n]
    return None


def _filter_by_hour_range(out: gpd.GeoDataFrame, franja: str, hora_col: str | None) -> gpd.GeoDataFrame:
    if not hora_col or hora_col not in out.columns or out.empty:
        return out
    h = out[hora_col].astype(str).str.extract(r"(\d{1,2})")[0]
    tmp_h = pd.to_numeric(h, errors="coerce")
    if franja == "noche":
        return out[(tmp_h >= 19) | (tmp_h <= 5)]
    if franja == "mañana":
        return out[(tmp_h >= 6) & (tmp_h <= 11)]
    if franja == "tarde":
        return out[(tmp_h >= 12) & (tmp_h <= 18)]
    return out


def _extract_filters(query: str, gdf: gpd.GeoDataFrame, plan: Dict[str, Any]) -> Tuple[gpd.GeoDataFrame, List[str]]:
    """Aplica filtros explícitos detectados por el plan y algunos filtros por texto."""
    q = _norm_text(query)
    out = gdf.copy()
    filters: List[str] = []
    detected = plan.get("filters_detected", {}) or {}

    if "year_range" in detected and "anio" in out.columns:
        y1, y2 = detected["year_range"]
        out = out[(out["anio"] >= y1) & (out["anio"] <= y2)]
        filters.append(f"años {y1}-{y2}")
    elif "year" in detected and "anio" in out.columns:
        year = int(detected["year"])
        out = out[out["anio"] == year]
        filters.append(f"año {year}")

    vic_col = _safe_col(out, COLS.get("victima"), ["victima", "tipo_victima", "actor", "condicion_victima", "tipo_victima_consolidado"])
    actor = detected.get("actor_vial")
    if actor and vic_col:
        actor_patterns = {
            "peatón": "peaton|peatones",
            "ciclista": "ciclista|ciclistas|bici|bicicleta",
            "motociclista": "motociclista|motociclistas|moto|motos",
            "conductor": "conductor|conductores",
            "pasajero": "pasajero|pasajeros",
        }
        regex = actor_patterns.get(actor, _norm_text(actor))
        out = out[out[vic_col].astype(str).map(_norm_text).str.contains(regex, na=False)]
        filters.append(f"actor vial {actor}")

    grav_col = _safe_col(out, COLS.get("gravedad"), ["gravedad", "severity", "condicion", "estado"])
    gravedad = detected.get("gravedad")
    if gravedad and grav_col:
        grav_norm = out[grav_col].astype(str).map(_norm_text)
        if gravedad == "fatal":
            out = out[grav_norm.str.contains("muerto|fallecido|fatal", na=False)]
            filters.append("siniestros fatales")
        elif gravedad == "herido":
            out = out[grav_norm.str.contains("herido|lesionado", na=False)]
            filters.append("siniestros con heridos")
        elif gravedad == "solo daños":
            out = out[grav_norm.str.contains("dano|daño|solo", na=False)]
            filters.append("siniestros de solo daños")

    if detected.get("temporalidad") == "fin_de_semana":
        if "dia_semana" in out.columns:
            dias = out["dia_semana"].astype(str).map(_norm_text)
            out = out[dias.isin(["saturday", "sunday", "sabado", "domingo"])]
            filters.append("fines de semana")

    hora_col = _safe_col(out, COLS.get("hora"), ["hora", "hora_accidente", "hora_ocurrencia_acc"])
    if detected.get("franja"):
        out = _filter_by_hour_range(out, detected["franja"], hora_col)
        filters.append(f"franja {detected['franja']}")

    # Localidad explícita: se compara con valores existentes.
    loc_col = _safe_col(out, COLS.get("localidad"), ["localidad", "nombre_localidad", "loc"])
    if loc_col and not out.empty:
        for loc in [v for v in out[loc_col].dropna().astype(str).unique() if len(str(v).strip()) > 2]:
            loc_norm = _norm_text(loc)
            if loc_norm and loc_norm in q:
                out = out[out[loc_col].astype(str).map(_norm_text) == loc_norm]
                filters.append(f"localidad {loc}")
                break

    return out, filters


def _format_filters(filters: List[str]) -> str:
    return ", ".join(filters) if filters else "toda la base disponible"


def _top_table(df: pd.DataFrame, columns: List[str], n: int = 10) -> List[Dict[str, Any]]:
    if df is None or df.empty:
        return []
    cols = [c for c in columns if c in df.columns]
    return df[cols].head(n).to_dict("records")


def _get_hour_stats(gdf: gpd.GeoDataFrame) -> List[Dict[str, Any]]:
    hora_col = _safe_col(gdf, COLS.get("hora"), ["hora", "hora_accidente", "hora_ocurrencia_acc"])
    if not hora_col or gdf.empty:
        return []
    try:
        h = gdf[hora_col].astype(str).str.extract(r"(\d{1,2})")[0]
        tmp = gdf.assign(_hora=pd.to_numeric(h, errors="coerce")).dropna(subset=["_hora"])
        tmp["_hora"] = tmp["_hora"].astype(int)
        top = tmp.groupby("_hora").size().sort_values(ascending=False).head(5)
        return [{"hora": f"{int(k):02d}:00", "casos": int(v)} for k, v in top.items()]
    except Exception:
        return []


def _get_basic_scope(gdf: gpd.GeoDataFrame) -> Dict[str, Any]:
    years = []
    if "anio" in gdf.columns and not gdf.empty:
        years = sorted([int(y) for y in gdf["anio"].dropna().unique()])
    fatal = int((gdf.get("gravedad_num", pd.Series(dtype=float)) == 3).sum()) if "gravedad_num" in gdf.columns else 0
    heridos = int((gdf.get("gravedad_num", pd.Series(dtype=float)) == 2).sum()) if "gravedad_num" in gdf.columns else 0
    return {
        "total": int(len(gdf)),
        "fatal": fatal,
        "heridos": heridos,
        "years": years,
        "periodo": f"{years[0]}-{years[-1]}" if years else "sin periodo identificable",
    }


def _group_stats(gdf: gpd.GeoDataFrame, group_col: str) -> pd.DataFrame:
    agg = (gdf.groupby(group_col)
           .agg(accidentes=("gravedad_num", "count"),
                gravedad_media=("gravedad_num", "mean"),
                fatales=("gravedad_num", lambda x: int((x == 3).sum())),
                heridos=("gravedad_num", lambda x: int((x == 2).sum())))
           .reset_index())
    if agg.empty:
        return agg
    max_acc = max(float(agg["accidentes"].max()), 1.0)
    agg["score_riesgo"] = ((agg["accidentes"] / max_acc) * 0.65 + (agg["gravedad_media"] / 3) * 0.35).round(3)
    return agg.sort_values(["score_riesgo", "accidentes"], ascending=False)


def _risk_analysis(gdf: gpd.GeoDataFrame, group_col: str, filters: List[str], ctx: Dict[str, Any]) -> Dict[str, Any]:
    scope = _get_basic_scope(gdf)
    if gdf.empty or not group_col or group_col not in gdf.columns:
        return _empty_result("risk", "No hay registros suficientes para identificar zonas de riesgo con los filtros solicitados.")

    agg = _group_stats(gdf, group_col)
    agg["participacion_%"] = (agg["accidentes"] / max(scope["total"], 1) * 100).round(1)
    top = agg.iloc[0]
    hours = _get_hour_stats(gdf)

    tipo_col = _safe_col(gdf, COLS.get("tipo"), ["clase", "tipo", "clase_accidente"])
    tipos = gdf[tipo_col].value_counts().head(5).to_dict() if tipo_col else {}
    rows = _top_table(agg, [group_col, "accidentes", "participacion_%", "gravedad_media", "fatales", "heridos", "score_riesgo"], 10)

    hour_txt = ", ".join([f"{h['hora']} ({h['casos']} casos)" for h in hours[:3]]) or "sin hora suficiente"
    tipos_txt = ", ".join([f"{k} ({v})" for k, v in tipos.items()]) or "sin clasificación suficiente"
    context_txt = context_to_text(ctx)

    respuesta = f"""
**La zona con mayor probabilidad relativa de accidente es {top[group_col]}**. Allí se concentran {int(top['accidentes']):,} siniestros, que equivalen al {top['participacion_%']:.1f}% de los {scope['total']:,} registros analizados. Además, la gravedad media es {top['gravedad_media']:.2f}/3, con {int(top['fatales']):,} eventos fatales y {int(top['heridos']):,} con heridos; por eso su score de riesgo es {top['score_riesgo']:.3f}.

El análisis se ejecutó sobre **{_format_filters(filters)}**. Los tipos de siniestro más frecuentes son {tipos_txt}, y las horas más críticas son {hour_txt}. {context_txt}

El mapa debe representar exactamente esta lectura: zonas priorizadas, densidad de siniestros y los puntos filtrados que originan el cálculo, no una visualización genérica de toda la base.
""".strip()

    return {
        "intent": "risk",
        "agente": AGENT_BY_INTENT["risk"],
        "respuesta": respuesta,
        "stats": {"scope": scope, "top_zonas": rows, "horas_pico": hours, "tipos": tipos, "filtros": filters, "contexto": ctx},
        "tables": {"Ranking de zonas de riesgo": rows},
        "gdf_analyzed": gdf,
        "group_col": group_col,
        "risk_df": agg,
        "map_title": f"Zonas de riesgo — {_format_filters(filters)}",
    }


def _vulnerable_analysis(gdf: gpd.GeoDataFrame, group_col: str, filters: List[str], ctx: Dict[str, Any]) -> Dict[str, Any]:
    scope = _get_basic_scope(gdf)
    vic_col = _safe_col(gdf, COLS.get("victima"), ["victima", "tipo_victima", "actor", "tipo_victima_consolidado"])
    if gdf.empty or not vic_col:
        return _empty_result("vulnerable", "No hay registros suficientes para identificar población vulnerable.")

    actor = (gdf.groupby(vic_col)
             .agg(casos=("gravedad_num", "count"),
                  gravedad_media=("gravedad_num", "mean"),
                  fatales=("gravedad_num", lambda x: int((x == 3).sum())),
                  heridos=("gravedad_num", lambda x: int((x == 2).sum())))
             .reset_index())
    actor["participacion_%"] = (actor["casos"] / max(scope["total"], 1) * 100).round(1)
    actor["vulnerabilidad_base"] = actor[vic_col].astype(str).map(lambda x: max([s for k, s in VULNERABILITY_BASE_SCORE.items() if k in _norm_text(x)] or [0.50]))
    actor["score_vulnerabilidad"] = (
        (actor["casos"] / max(float(actor["casos"].max()), 1.0)) * 0.45 +
        (actor["gravedad_media"] / 3) * 0.30 +
        actor["vulnerabilidad_base"] * 0.25
    ).round(3)
    actor = actor.sort_values(["score_vulnerabilidad", "casos"], ascending=False)
    top_actor = actor.iloc[0]

    vuln_mask = gdf[vic_col].astype(str).map(_norm_text).str.contains("peaton|ciclista|motociclista|moto", na=False)
    vuln_gdf = gdf[vuln_mask] if vuln_mask.any() else gdf
    zonas = []
    if group_col and group_col in vuln_gdf.columns:
        zonas_df = vuln_gdf.groupby(group_col).size().sort_values(ascending=False).head(10).reset_index(name="casos_vulnerables")
        zonas = zonas_df.to_dict("records")

    actor_rows = _top_table(actor, [vic_col, "casos", "participacion_%", "gravedad_media", "fatales", "heridos", "score_vulnerabilidad"], 10)
    zonas_txt = ", ".join([f"{z[group_col]} ({z['casos_vulnerables']} casos)" for z in zonas[:3]]) if zonas else "sin concentración espacial clara"
    context_txt = context_to_text(ctx)

    respuesta = f"""
**La población más vulnerable es {top_actor[vic_col]}**, con {int(top_actor['casos']):,} casos, {top_actor['participacion_%']:.1f}% de participación y una gravedad media de {top_actor['gravedad_media']:.2f}/3. Su score de vulnerabilidad es {top_actor['score_vulnerabilidad']:.3f}, porque combina frecuencia, gravedad y nivel de exposición física del actor vial.

Bajo **{_format_filters(filters)}**, las zonas donde más se concentran actores vulnerables son {zonas_txt}. {context_txt}

La respuesta no se basa sólo en contar víctimas: contrasta frecuencia, gravedad, actor vial y localización para identificar dónde la vulnerabilidad se convierte en problema territorial.
""".strip()

    return {
        "intent": "vulnerable",
        "agente": AGENT_BY_INTENT["vulnerable"],
        "respuesta": respuesta,
        "stats": {"scope": scope, "actores": actor_rows, "zonas_vulnerables": zonas, "filtros": filters, "contexto": ctx},
        "tables": {"Ranking de población vulnerable": actor_rows, "Zonas con población vulnerable": zonas},
        "gdf_analyzed": vuln_gdf,
        "group_col": group_col,
        "map_title": f"Población vulnerable — {_format_filters(filters)}",
    }


def _mitigation_analysis(gdf: gpd.GeoDataFrame, group_col: str, filters: List[str], ctx: Dict[str, Any]) -> Dict[str, Any]:
    scope = _get_basic_scope(gdf)
    if gdf.empty:
        return _empty_result("mitigation", "No hay registros suficientes para recomendar mecanismos de reducción.")

    tipo_col = _safe_col(gdf, COLS.get("tipo"), ["clase", "tipo", "clase_accidente"])
    vic_col = _safe_col(gdf, COLS.get("victima"), ["victima", "tipo_victima", "actor", "tipo_victima_consolidado"])

    zonas = []
    if group_col and group_col in gdf.columns:
        zonas_df = (_group_stats(gdf, group_col).head(8))
        zonas = zonas_df.round({"gravedad_media": 2}).to_dict("records")

    tipos = gdf[tipo_col].value_counts().head(5).to_dict() if tipo_col else {}
    actores = gdf[vic_col].value_counts().head(5).to_dict() if vic_col else {}
    hours = _get_hour_stats(gdf)
    top_tipo = _norm_text(next(iter(tipos.keys()), ""))
    top_actor = _norm_text(next(iter(actores.keys()), ""))
    top_zone = zonas[0].get(group_col, "zonas críticas") if zonas else "zonas críticas"

    medidas = []
    if "atropello" in top_tipo or "peaton" in top_actor:
        medidas.append({"problema": "Alta exposición peatonal o atropellos", "medida": "Cruces seguros, pacificación a 30 km/h, refugios peatonales, iluminación y control de giros", "donde": top_zone})
    if "choque" in top_tipo:
        medidas.append({"problema": "Choques recurrentes", "medida": "Gestión de intersecciones, semaforización inteligente, canalización de giros y control de velocidad", "donde": top_zone})
    if "moto" in top_actor or "motociclista" in top_actor:
        medidas.append({"problema": "Alta afectación a motociclistas", "medida": "Control de velocidad, gestión de adelantamientos, fiscalización nocturna y campañas focalizadas", "donde": top_zone})
    if ctx.get("proximity", {}).get("red_semaforica", {}).get("used"):
        medidas.append({"problema": "Siniestros cercanos a red semafórica", "medida": "Auditoría semafórica, revisión de tiempos, fases peatonales y visibilidad de señales", "donde": top_zone})
    if ctx.get("proximity", {}).get("malla_vial", {}).get("used"):
        medidas.append({"problema": "Concentración sobre corredores viales", "medida": "Intervenciones por corredor: reducción de velocidad, demarcación, señalización y rediseño de puntos conflictivos", "donde": top_zone})
    if not medidas:
        medidas.append({"problema": "Concentración espacial de siniestros", "medida": "Intervención integral con señalización, control, mantenimiento vial y pedagogía focalizada", "donde": top_zone})

    tipos_txt = ", ".join([f"{k} ({v})" for k, v in tipos.items()]) or "sin clasificación suficiente"
    actores_txt = ", ".join([f"{k} ({v})" for k, v in actores.items()]) or "sin actor vial suficiente"
    context_txt = context_to_text(ctx)

    respuesta = f"""
Los mecanismos deben concentrarse en **{top_zone}** y en las zonas con mayor recurrencia, porque allí se concentra la mayor carga de siniestros dentro de **{_format_filters(filters)}**. Los tipos más frecuentes son {tipos_txt}, y los actores más afectados son {actores_txt}.

La recomendación principal es combinar medidas de infraestructura, control y gestión operacional: {medidas[0]['medida']}. {context_txt}

Estas medidas no salen de una lista genérica: se derivan de los tipos de accidente, actores viales, horas críticas, zonas de concentración y capas de infraestructura cercanas a los siniestros filtrados.
""".strip()

    return {
        "intent": "mitigation",
        "agente": AGENT_BY_INTENT["mitigation"],
        "respuesta": respuesta,
        "stats": {"scope": scope, "zonas": zonas, "tipos": tipos, "actores": actores, "horas_pico": hours, "medidas": medidas, "filtros": filters, "contexto": ctx},
        "tables": {"Medidas recomendadas según evidencia": medidas, "Zonas prioritarias de intervención": zonas},
        "gdf_analyzed": gdf,
        "group_col": group_col,
        "map_title": f"Mecanismos de reducción — {_format_filters(filters)}",
    }


def _priority_analysis(gdf: gpd.GeoDataFrame, group_col: str, filters: List[str], ctx: Dict[str, Any]) -> Dict[str, Any]:
    scope = _get_basic_scope(gdf)
    vic_col = _safe_col(gdf, COLS.get("victima"), ["victima", "tipo_victima", "actor", "tipo_victima_consolidado"])
    if gdf.empty or not group_col or group_col not in gdf.columns:
        return _empty_result("priority", "No hay registros suficientes para calcular una priorización territorial.")

    agg = (gdf.groupby(group_col)
           .agg(n_accidentes=("gravedad_num", "count"),
                gravedad_media=("gravedad_num", "mean"),
                fatales=("gravedad_num", lambda x: int((x == 3).sum())),
                heridos=("gravedad_num", lambda x: int((x == 2).sum())))
           .reset_index())

    if vic_col:
        vuln = (gdf[gdf[vic_col].astype(str).map(_norm_text).str.contains("peaton|ciclista|motociclista|moto", na=False)]
                .groupby(group_col).size().reset_index(name="n_vulnerables"))
        agg = agg.merge(vuln, on=group_col, how="left").fillna({"n_vulnerables": 0})
    else:
        agg["n_vulnerables"] = 0

    agg["frec_norm"] = agg["n_accidentes"] / max(float(agg["n_accidentes"].max()), 1.0)
    agg["grav_norm"] = agg["gravedad_media"] / 3
    agg["vuln_norm"] = agg["n_vulnerables"] / max(float(agg["n_vulnerables"].max()), 1.0)
    # Si hubo cruce vial, se incorpora como evidencia territorial; de lo contrario usa frecuencia como proxy.
    via_ctx = ctx.get("proximity", {}).get("malla_vial", {})
    via_factor = min((via_ctx.get("porcentaje", 0) or 0) / 100, 1) if via_ctx.get("used") else 0
    agg["via_norm"] = (agg["frec_norm"] * 0.7 + via_factor * 0.3).clip(0, 1)

    w = PRIORITY_WEIGHTS
    agg["score_po"] = (
        agg["frec_norm"] * w["frecuencia_accidentes"] +
        agg["grav_norm"] * w["gravedad_promedio"] +
        agg["vuln_norm"] * w["vulnerabilidad_pob"] +
        agg["via_norm"] * w["estado_via"]
    ).round(3)

    def classify(score: float) -> str:
        if score >= 0.70:
            return "CRÍTICA"
        if score >= 0.50:
            return "ALTA"
        if score >= 0.30:
            return "MEDIA"
        return "BAJA"

    def instrument(priority: str) -> str:
        if priority == "CRÍTICA":
            return "Proyecto de seguridad vial e infraestructura prioritaria"
        if priority == "ALTA":
            return "Zona de gestión de riesgo vial y control de velocidad"
        if priority == "MEDIA":
            return "Mejoramiento de espacio público, cruces y señalización"
        return "Monitoreo, pedagogía y mantenimiento rutinario"

    agg["prioridad_po"] = agg["score_po"].map(classify)
    agg["instrumento_po"] = agg["prioridad_po"].map(instrument)
    agg = agg.sort_values(["score_po", "n_accidentes"], ascending=False)

    rows = _top_table(agg, [group_col, "n_accidentes", "gravedad_media", "fatales", "heridos", "n_vulnerables", "score_po", "prioridad_po", "instrumento_po"], 12)
    top = agg.iloc[0]
    resumen = agg["prioridad_po"].value_counts().to_dict()
    context_txt = context_to_text(ctx)

    respuesta = f"""
Para priorizar la gestión del riesgo en el PO/POT, la primera zona debería ser **{top[group_col]}**, con score {top['score_po']:.3f}. Registra {int(top['n_accidentes']):,} siniestros, {int(top['fatales']):,} fatales, {int(top['heridos']):,} con heridos y {int(top['n_vulnerables']):,} casos asociados a actores vulnerables. Su clasificación es **{top['prioridad_po']}**, por lo que requiere {top['instrumento_po'].lower()}.

La matriz pondera frecuencia ({w['frecuencia_accidentes']:.0%}), gravedad ({w['gravedad_promedio']:.0%}), vulnerabilidad ({w['vulnerabilidad_pob']:.0%}) y criticidad vial/contextual ({w['estado_via']:.0%}). Bajo **{_format_filters(filters)}**, el resumen de prioridad es {resumen}. {context_txt}

El mapa adecuado es un coroplético por unidad territorial priorizada, acompañado de los puntos filtrados, porque la decisión de ordenamiento no se toma accidente por accidente sino por zonas de intervención.
""".strip()

    return {
        "intent": "priority",
        "agente": AGENT_BY_INTENT["priority"],
        "respuesta": respuesta,
        "stats": {"scope": scope, "matriz_prioridad": rows, "resumen_prioridad": resumen, "filtros": filters, "contexto": ctx},
        "tables": {"Matriz de priorización territorial": rows},
        "priority_df": agg,
        "gdf_analyzed": gdf,
        "group_col": group_col,
        "map_title": f"Priorización territorial PO/POT — {_format_filters(filters)}",
    }


def _climate_analysis(gdf: gpd.GeoDataFrame, group_col: str, filters: List[str], ctx: Dict[str, Any]) -> Dict[str, Any]:
    scope = _get_basic_scope(gdf)
    climate = ctx.get("climate") or {}
    if not climate.get("used"):
        return _empty_result("climate", "La base de siniestros cargó, pero no encontré clima asociado por fecha para los registros filtrados.")

    rows = []
    for col, val in (climate.get("numericas") or {}).items():
        rows.append({"variable_climatica": col.replace("clima_", ""), **val})
    for col, val in (climate.get("categoricas") or {}).items():
        rows.append({"variable_climatica": col.replace("clima_", ""), "valores_frecuentes": val})
    context_txt = context_to_text(ctx)

    respuesta = f"""
Para la pregunta climática se analizaron **{scope['total']:,} siniestros** dentro de **{_format_filters(filters)}**. {context_txt}

Esta lectura permite describir las condiciones meteorológicas asociadas al día del siniestro, pero no debe interpretarse automáticamente como causalidad: para afirmar causalidad haría falta comparar contra días sin siniestros y controlar exposición, hora, tipo de vía y volumen de tránsito.
""".strip()
    return {
        "intent": "climate",
        "agente": AGENT_BY_INTENT["climate"],
        "respuesta": respuesta,
        "stats": {"scope": scope, "clima": climate, "filtros": filters, "contexto": ctx},
        "tables": {"Resumen climático asociado": rows},
        "gdf_analyzed": gdf,
        "group_col": group_col,
        "map_title": f"Siniestros con contexto climático — {_format_filters(filters)}",
    }


def _empty_result(intent: str, message: str) -> Dict[str, Any]:
    return {
        "intent": intent,
        "agente": AGENT_BY_INTENT.get(intent, "DataCrossAgent"),
        "respuesta": message,
        "hide_visuals": True,
        "stats": {},
        "tables": {},
    }


def _finalize(result: Dict[str, Any], plan: Dict[str, Any], filters: List[str], spatial_meta: Dict[str, Any], query: str) -> Dict[str, Any]:
    result["analysis_plan"] = plan
    result["filters_applied"] = filters
    result["spatial_unit"] = plan.get("spatial_unit")
    result["map_kind"] = plan.get("map_kind")
    result["query"] = query
    result["spatial_meta"] = spatial_meta
    result["agente_usado"] = result.get("agente")
    result.setdefault("stats", {})["analysis_plan"] = plan
    result.setdefault("stats", {})["spatial_meta"] = spatial_meta
    return result


def run_evidence_analysis(query: str,
                          gdf: gpd.GeoDataFrame,
                          sector_gdf: gpd.GeoDataFrame | None = None,
                          upz_gdf: gpd.GeoDataFrame | None = None,
                          pois_gdf: gpd.GeoDataFrame | None = None,
                          clima_df: pd.DataFrame | None = None,
                          vias_gdf: gpd.GeoDataFrame | None = None,
                          camaras_gdf: gpd.GeoDataFrame | None = None,
                          semaforos_gdf: gpd.GeoDataFrame | None = None) -> Dict[str, Any]:
    if gdf is None or gdf.empty:
        return _empty_result("general", "No hay base de datos de siniestros cargada para responder la pregunta.")

    plan = build_analysis_plan(query)
    filtered, filters = _extract_filters(query, gdf, plan)
    if filtered.empty:
        result = _empty_result(plan.get("intent", "general"), f"No encontré registros para responder con los filtros: {_format_filters(filters)}.")
        return _finalize(result, plan, filters, {}, query)

    enriched, group_col, spatial_meta = ensure_spatial_unit(filtered, plan, upz_gdf=upz_gdf, sector_gdf=sector_gdf)
    if not group_col:
        group_col = _safe_col(enriched, COLS.get("localidad"), ["localidad", "nombre_localidad", "loc"])

    ctx = build_context(
        enriched,
        plan,
        pois_gdf=pois_gdf,
        camaras_gdf=camaras_gdf,
        semaforos_gdf=semaforos_gdf,
        vias_gdf=vias_gdf,
        clima_df=clima_df,
    )
    ctx["spatial_meta"] = spatial_meta

    intent = plan.get("intent", "general")
    if intent == "risk":
        result = _risk_analysis(enriched, group_col, filters, ctx)
    elif intent == "vulnerable":
        result = _vulnerable_analysis(enriched, group_col, filters, ctx)
    elif intent == "mitigation":
        result = _mitigation_analysis(enriched, group_col, filters, ctx)
    elif intent == "priority":
        result = _priority_analysis(enriched, group_col, filters, ctx)
    elif intent == "climate":
        result = _climate_analysis(enriched, group_col, filters, ctx)
    else:
        # Para preguntas abiertas sobre siniestralidad, se da una respuesta general territorial.
        result = _risk_analysis(enriched, group_col, filters, ctx)
        result["intent"] = "general"
        result["agente"] = AGENT_BY_INTENT["general"]

    return _finalize(result, plan, filters, spatial_meta, query)
