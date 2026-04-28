# -*- coding: utf-8 -*-
"""
Orchestrator: coordina el flujo multi-agente.

Flujo:
1. QueryPlannerAgent decide intención, capas, unidad espacial, mapa y gráficos.
2. EvidenceEngine cruza datos y calcula evidencia real.
3. ResponseSynthesizerAgent usa Ollama sólo para redactar, sin inventar cifras.
4. Streamlit renderiza tablas, gráficas y mapa con el mismo subconjunto de datos.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from agents.base_agent import BaseAgent
from agents.query_planner import detect_intent
from agents.evidence_engine import run_evidence_analysis, AGENT_BY_INTENT
from agents.response_synthesizer import ResponseSynthesizerAgent


class Orchestrator(BaseAgent):
    NAME = "Orchestrator"

    def __init__(self, siniestros_gdf=None, upz_gdf=None, pois_gdf=None,
                 sectors_gdf=None, camaras_gdf=None, semaforos_gdf=None,
                 demografia_df=None, clima_df=None, vias_gdf=None):
        super().__init__()
        self.siniestros = siniestros_gdf
        self.upz = upz_gdf
        self.pois = pois_gdf
        self.sectors = sectors_gdf
        self.camaras = camaras_gdf
        self.semaforos = semaforos_gdf
        self.demografia = demografia_df
        self.clima = clima_df
        self.vias = vias_gdf
        self.synthesizer = ResponseSynthesizerAgent()

    def route(self, query: str) -> str:
        return detect_intent(query)

    def run(self, query: str, data: dict = None) -> dict:
        data = data or {}
        gdf = data.get("siniestros", self.siniestros)
        sectors = data.get("sectors", self.sectors)
        upz = data.get("upz", self.upz)
        pois = data.get("pois", self.pois)
        clima = data.get("clima", self.clima)
        vias = data.get("vias", self.vias)
        camaras = data.get("camaras", self.camaras)
        semaforos = data.get("semaforos", self.semaforos)

        result = run_evidence_analysis(
            query=query,
            gdf=gdf,
            sector_gdf=sectors,
            upz_gdf=upz,
            pois_gdf=pois,
            clima_df=clima,
            vias_gdf=vias,
            camaras_gdf=camaras,
            semaforos_gdf=semaforos,
        )

        # Redacción final con LLM local, usando sólo evidencia calculada.
        try:
            result["respuesta_base"] = result.get("respuesta", "")
            result["respuesta"] = self.synthesizer.synthesize(query, result)
        except Exception:
            pass

        # Adjuntar capas para el mapa dinámico.
        result["pois_gdf"] = pois
        result["camaras_gdf"] = camaras
        result["semaforos_gdf"] = semaforos
        result["demografia_df"] = data.get("demografia", self.demografia)
        result["vias_gdf"] = vias
        result["clima_df"] = clima
        result["upz_gdf"] = upz
        result["sectors_gdf"] = sectors

        intent = result.get("intent", "general")
        result["agente_usado"] = result.get("agente", AGENT_BY_INTENT.get(intent, "DataCrossAgent"))
        return result

    def get_data_summary(self) -> str:
        lines = []
        if self.siniestros is not None:
            lines.append(f"✅ Siniestros: {len(self.siniestros):,} registros")
            if "anio" in self.siniestros.columns and len(self.siniestros) > 0:
                years = sorted(self.siniestros["anio"].dropna().unique().astype(int))
                if years:
                    lines.append(f"   Período: {years[0]} – {years[-1]}")
        else:
            lines.append("⚠️ Sin datos de siniestros")

        for label, layer in [
            ("Sectores", self.sectors), ("UPZ", self.upz), ("POI", self.pois),
            ("Cámaras", self.camaras), ("Semáforos", self.semaforos), ("Malla vial", self.vias)
        ]:
            if layer is not None:
                try:
                    lines.append(f"✅ {label}: {len(layer):,}")
                except Exception:
                    lines.append(f"✅ {label}: cargado")
        if self.clima is not None:
            lines.append(f"✅ Clima histórico: {len(self.clima):,} filas")
        return "\n".join(lines)
