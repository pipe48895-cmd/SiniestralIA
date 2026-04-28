"""
Agente 3 — Mecanismos de Reducción de Accidentes
Responde: ¿Qué mecanismos pueden implementarse para reducir los accidentes?
"""
import pandas as pd
import geopandas as gpd
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from agents.base_agent import BaseAgent
from config import COLS
from tools.weather_tool import get_weather_summary


# Base de conocimiento de mecanismos (dominio cerrado)
MECANISMOS_BASE = """
=== BASE DE CONOCIMIENTO: MECANISMOS DE REDUCCIÓN DE ACCIDENTES VIALES ===

INFRAESTRUCTURA:
- Instalación de semáforos inteligentes en intersecciones críticas
- Resaltos y reductores de velocidad en zonas escolares y hospitalarias
- Señalización horizontal y vertical mejorada
- Iluminación de vías en puntos ciegos
- Ciclovías segregadas físicamente del tráfico motorizado
- Mejoramiento de la malla vial (bacheo, pavimento)
- Puentes peatonales en vías de alta velocidad
- Orejas de bus y paraderos formales en el SITP

REGULACIÓN Y CONTROL:
- Fotomultas y radares de velocidad en corredores de alta siniestralidad
- Operativos de alcoholimetría (especialmente viernes y sábados)
- Restricción de circulación de motocicletas en horarios nocturnos
- Control de carga y dimensiones de vehículos pesados
- Revisión técnico-mecánica rigurosa

EDUCACIÓN Y CULTURA VIAL:
- Campañas de prevención en colegios de zonas de alta siniestralidad
- Programas de manejo defensivo para conductores profesionales
- Capacitación a ciclistas sobre normativa vial
- Campañas de uso del casco para motociclistas

TECNOLOGÍA E INTELIGENCIA:
- Sistemas de video vigilancia con IA para detección de infracciones
- Apps de reporte ciudadano de zonas de riesgo
- Análisis predictivo de accidentes con datos históricos + clima
- Señalización variable según condiciones climáticas

SALUD Y EMERGENCIAS:
- Fortalecimiento del tiempo de respuesta de ambulancias
- Primeros auxilios en puntos de alta siniestralidad
- Helipuertos para emergencias en zonas alejadas
"""


class MitigationAgent(BaseAgent):
    NAME = "MitigationAgent"

    def run(self, query: str, data: dict = None) -> dict:
        gdf: gpd.GeoDataFrame = data.get("siniestros") if data else None
        if gdf is None or gdf.empty:
            return {"respuesta": "No cuento con información de siniestros para recomendar mecanismos de mitigación.", "hide_visuals": True}

        # 1. FILTRADO DINÁMICO
        q_lower = query.lower()
        import re
        applied_filters = []
        
        # Filtro de Año
        year_match = re.search(r'\b(201[5-9]|202[0-5])\b', q_lower)
        if year_match:
            year = int(year_match.group(1))
            gdf = gdf[gdf["anio"] == year]
            applied_filters.append(f"Año {year}")

        # 2. ESTADÍSTICAS Y CONTEXTO
        stats = self._compute_mitigation_context(gdf)
        context_text = f"Filtros aplicados: {', '.join(applied_filters) if applied_filters else 'Ninguno'}\n"
        context_text += MECANISMOS_BASE + "\n\n" + self._build_context(stats)

        # Enriquecer con clima actual
        try:
            from tools.weather_tool import get_weather_summary
            weather = get_weather_summary()
            context_text += f"\n\n=== CLIMA ACTUAL ===\n{weather}"
        except Exception:
            pass

        # 3. SÍNTESIS LLM
        respuesta_llm = self._ask_llm(
            prompt=f"Proporciona recomendaciones lógicas y basadas en datos para: {query}",
            context=context_text
        )

        return {
            "agente":       self.NAME,
            "respuesta":    respuesta_llm,
            "intent":       "mitigation",
            "map_title":    f"Plan de Mitigación: {', '.join(applied_filters) if applied_filters else 'Bogotá'}",
            "gdf_analyzed": gdf,
            "stats":        stats,
            "group_col":    COLS["localidad"]
        }

    def _compute_mitigation_context(self, gdf: gpd.GeoDataFrame) -> dict:
        stats = {}
        victima_col   = COLS["victima"]
        localidad_col = COLS["localidad"]
        tipo_col      = COLS["tipo"]

        # Factores de riesgo identificados
        if localidad_col in gdf.columns and "gravedad_num" in gdf.columns:
            top_risk = (gdf.groupby(localidad_col)
                        .agg(n=("gravedad_num", "count"), g=("gravedad_num", "mean"))
                        .assign(score=lambda x: (x.n/x.n.max())*0.6 + (x.g/3)*0.4)
                        .sort_values("score", ascending=False)
                        .head(5))
            stats["top_zonas_riesgo"] = top_risk["score"].round(3).to_dict()

        # Tipo de accidente predominante
        if tipo_col in gdf.columns:
            stats["tipos_predominantes"] = (gdf[tipo_col].value_counts()
                                            .head(3).to_dict())

        # Víctimas más afectadas
        if victima_col in gdf.columns:
            stats["victimas_principales"] = (gdf[victima_col].value_counts()
                                             .head(3).to_dict())

        return stats

    def _build_context(self, stats: dict) -> str:
        lines = ["=== CONTEXTO DE DATOS PARA RECOMENDACIONES ===\n"]

        if "top_zonas_riesgo" in stats:
            lines.append("Zonas prioritarias de intervención:")
            for zona, score in stats["top_zonas_riesgo"].items():
                lines.append(f"  • {zona} (score: {score:.3f})")

        if "tipos_predominantes" in stats:
            lines.append("\nTipos de accidente que requieren atención:")
            for tipo, cnt in stats["tipos_predominantes"].items():
                lines.append(f"  • {tipo}: {cnt:,} casos")

        if "victimas_principales" in stats:
            lines.append("\nPoblación que más requiere protección:")
            for vic, cnt in stats["victimas_principales"].items():
                lines.append(f"  • {vic}: {cnt:,} víctimas")

        return "\n".join(lines)
