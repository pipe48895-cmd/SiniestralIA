# -*- coding: utf-8 -*-
"""
QueryPlannerAgent: convierte la pregunta del usuario en un plan de análisis.

Este agente NO calcula datos. Su trabajo es decidir:
- qué intención tiene la pregunta,
- qué filtros explícitos hay,
- qué unidad espacial conviene usar,
- qué capas auxiliares realmente aportan,
- qué tipo de mapa y gráficas deben generarse.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, asdict
from typing import Any, Dict, List


def _norm(text: Any) -> str:
    txt = str(text or "").strip().lower()
    txt = "".join(c for c in unicodedata.normalize("NFD", txt) if unicodedata.category(c) != "Mn")
    return txt


def _has(q: str, terms: List[str]) -> bool:
    q = _norm(q)
    for term in terms:
        t = _norm(term)
        if len(t) <= 3:
            if re.search(rf"\b{re.escape(t)}\b", q):
                return True
        elif t in q:
            return True
    return False


@dataclass
class AnalysisPlan:
    intent: str
    spatial_unit: str
    required_layers: List[str]
    map_kind: str
    chart_focus: List[str]
    answer_focus: List[str]
    filters_detected: Dict[str, Any]
    reasoning: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class QueryPlannerAgent:
    NAME = "QueryPlannerAgent"

    RISK_TERMS = [
        "zona", "zonas", "donde", "lugar", "localidad", "sector", "upz", "probabilidad",
        "ocurrencia", "riesgo", "critico", "critica", "hotspot", "concentracion", "punto critico",
        "mayor", "menor", "ranking", "top"
    ]
    VULNERABLE_TERMS = [
        "vulnerable", "poblacion", "actor vial", "victima", "victimas", "peaton", "peatones",
        "ciclista", "ciclistas", "motociclista", "motociclistas", "moto", "adulto", "nino", "niño",
        "mujer", "hombre", "edad", "sexo", "genero"
    ]
    MITIGATION_TERMS = [
        "mecanismo", "mecanismos", "reducir", "mitigar", "prevenir", "solucion", "medida",
        "estrategia", "intervencion", "acciones", "recomendacion", "mejorar", "seguridad vial"
    ]
    PRIORITY_TERMS = [
        "priorizar", "prioridad", "po", "pot", "ordenamiento", "gestion del riesgo", "presupuesto",
        "inversion", "intervenir primero", "plan de ordenamiento", "politica publica"
    ]
    CLIMATE_TERMS = [
        "clima", "lluvia", "lluvioso", "precipitacion", "temperatura", "viento", "humedad", "dia",
        "condiciones climaticas", "meteorologico", "meteorologica"
    ]
    POI_TERMS = [
        "poi", "puntos de interes", "colegio", "escuela", "universidad", "hospital", "clinica", "bar",
        "estacion", "portal", "paradero", "sitio", "equipamiento", "infraestructura cercana", "cerca"
    ]
    VIA_TERMS = [
        "via", "vias", "avenida", "calle", "carrera", "corredor", "malla vial", "interseccion",
        "direccion", "tramo", "red vial", "arteria"
    ]
    CONTROL_TERMS = [
        "camara", "camaras", "salvavidas", "semaforo", "semaforos", "control", "fotodeteccion",
        "senalizacion", "señalizacion"
    ]

    def detect_intent(self, query: str) -> str:
        q = _norm(query)
        # Orden intencional: priorización y mitigación son preguntas de decisión; riesgo es espacial.
        if _has(q, self.PRIORITY_TERMS):
            return "priority"
        if _has(q, self.MITIGATION_TERMS):
            return "mitigation"
        if _has(q, self.RISK_TERMS):
            return "risk"
        if _has(q, self.VULNERABLE_TERMS):
            return "vulnerable"
        if _has(q, self.CLIMATE_TERMS):
            return "climate"
        return "general"

    def detect_filters(self, query: str) -> Dict[str, Any]:
        q = _norm(query)
        filters: Dict[str, Any] = {}

        years = re.findall(r"\b(201[5-9]|202[0-9])\b", q)
        if len(years) >= 2:
            y1, y2 = sorted([int(years[0]), int(years[1])])
            filters["year_range"] = [y1, y2]
        elif len(years) == 1:
            filters["year"] = int(years[0])

        actors = {
            "peatón": ["peaton", "peatones"],
            "ciclista": ["ciclista", "ciclistas", "bici", "bicicleta"],
            "motociclista": ["motociclista", "motociclistas", "moto", "motos"],
            "conductor": ["conductor", "conductores"],
            "pasajero": ["pasajero", "pasajeros"],
        }
        for label, pats in actors.items():
            if any(p in q for p in pats):
                filters["actor_vial"] = label
                break

        if _has(q, ["fatal", "fatales", "muerto", "muertos", "fallecido", "muerte"]):
            filters["gravedad"] = "fatal"
        elif _has(q, ["herido", "heridos", "lesionado", "lesionados"]):
            filters["gravedad"] = "herido"
        elif _has(q, ["solo danos", "solo daños", "danos", "daños"]):
            filters["gravedad"] = "solo daños"

        if _has(q, ["fin de semana", "fines de semana", "sabado", "sábado", "domingo"]):
            filters["temporalidad"] = "fin_de_semana"
        if _has(q, ["noche", "nocturno", "madrugada"]):
            filters["franja"] = "noche"
        elif _has(q, ["mañana", "manana"]):
            filters["franja"] = "mañana"
        elif _has(q, ["tarde"]):
            filters["franja"] = "tarde"

        return filters

    def choose_spatial_unit(self, query: str, intent: str) -> str:
        q = _norm(query)
        # V4: se prioriza Sector Catastral; UPZ queda fuera del análisis operativo.
        # Localidad sólo se usa cuando el usuario la pide explícitamente.
        if "localidad" in q or "localidades" in q:
            return "localidad"
        if "sector" in q or "catastral" in q:
            return "sector"
        if "upz" in q:
            return "sector"
        if intent in ["risk", "priority", "mitigation", "vulnerable", "general", "climate"]:
            return "sector"
        return "localidad"

    def choose_layers(self, query: str, intent: str) -> List[str]:
        q = _norm(query)
        layers = ["siniestros"]

        # Clima se agrega como contexto por defecto porque el proyecto lo exige, pero se marca como capa fuerte
        # si la pregunta habla explícitamente de lluvia/temperatura/etc.
        layers.append("clima")

        if intent in ["risk", "priority", "mitigation"] or _has(q, ["zona", "sector", "upz", "localidad"]):
            layers.append("sector_catastral")
        if intent in ["mitigation", "priority"] or _has(q, self.POI_TERMS):
            layers.append("poi")
        if intent in ["risk", "mitigation", "priority"] or _has(q, self.VIA_TERMS):
            layers.append("malla_vial")
        if intent in ["mitigation", "priority"] or _has(q, self.CONTROL_TERMS):
            layers.extend(["camaras_salvavidas", "red_semaforica"])
        if intent == "vulnerable":
            layers.extend(["sector_catastral", "poi", "malla_vial"])

        # Si el usuario menciona capas explícitas, forzarlas aunque la intención sea otra.
        if _has(q, self.POI_TERMS):
            layers.append("poi")
        if _has(q, self.VIA_TERMS):
            layers.append("malla_vial")
        if _has(q, ["camara", "camaras", "salvavidas"]):
            layers.append("camaras_salvavidas")
        if _has(q, ["semaforo", "semaforos"]):
            layers.append("red_semaforica")

        return list(dict.fromkeys(layers))

    def choose_map_kind(self, intent: str, spatial_unit: str, layers: List[str]) -> str:
        if intent == "priority":
            return "choropleth_priority"
        if intent == "vulnerable":
            return "vulnerable_heat_points"
        if intent == "mitigation":
            return "hotspots_infrastructure"
        if spatial_unit in ["sector"]:
            return "choropleth_heat_points"
        return "heat_points"

    def plan(self, query: str) -> Dict[str, Any]:
        intent = self.detect_intent(query)
        spatial_unit = self.choose_spatial_unit(query, intent)
        layers = self.choose_layers(query, intent)
        map_kind = self.choose_map_kind(intent, spatial_unit, layers)
        filters = self.detect_filters(query)

        chart_focus = ["tendencia", "gravedad"]
        if intent in ["risk", "priority", "mitigation"]:
            chart_focus.extend(["ranking_zonas", "hora"])
        if intent == "vulnerable":
            chart_focus.extend(["actor_vial", "zonas_vulnerables"])
        if "clima" in layers:
            chart_focus.append("clima")
        if "poi" in layers:
            chart_focus.append("proximidad_poi")
        if "malla_vial" in layers:
            chart_focus.append("vias")

        answer_focus = ["respuesta directa", "cifras calculadas", "lectura territorial", "limitaciones de datos"]
        if "clima" in layers:
            answer_focus.append("condiciones climáticas del día")
        if any(l in layers for l in ["poi", "camaras_salvavidas", "red_semaforica", "malla_vial"]):
            answer_focus.append("contexto de infraestructura cercana")

        reasoning = (
            f"Se clasificó la pregunta como '{intent}', se usará la unidad espacial '{spatial_unit}', "
            f"y se consultarán las capas: {', '.join(layers)}. El mapa será '{map_kind}'."
        )
        return AnalysisPlan(intent, spatial_unit, layers, map_kind, chart_focus, answer_focus, filters, reasoning).to_dict()


def build_analysis_plan(query: str) -> Dict[str, Any]:
    return QueryPlannerAgent().plan(query)


def detect_intent(query: str) -> str:
    return QueryPlannerAgent().detect_intent(query)
