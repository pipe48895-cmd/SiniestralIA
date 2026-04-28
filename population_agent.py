"""
Agente 2 — Población Vulnerable
Responde: ¿Qué población es vulnerable?
Usa datos de tipo de víctima de los siniestros + estimaciones de densidad por zona.
"""
import pandas as pd
import geopandas as gpd
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from agents.base_agent import BaseAgent
from config import COLS


# Perfiles de vulnerabilidad con criterios objetivos
VULNERABILITY_PROFILES = {
    "Peatón":       {"score": 1.0, "razon": "Sin protección física, alta exposición"},
    "Ciclista":     {"score": 0.9, "razon": "Baja protección, convive con tráfico pesado"},
    "Motociclista": {"score": 0.7, "razon": "Alta velocidad, menor protección que automóvil"},
    "Pasajero":     {"score": 0.4, "razon": "Protección media, depende del conductor"},
    "Conductor":    {"score": 0.3, "razon": "Mayor protección vehicular"},
}


class PopulationAgent(BaseAgent):
    NAME = "PopulationAgent"

    def run(self, query: str, data: dict = None) -> dict:
        gdf: gpd.GeoDataFrame = data.get("siniestros") if data else None
        if gdf is None or gdf.empty:
            return {"respuesta": "No cuento con información de siniestros para analizar la población vulnerable.", "hide_visuals": True}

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

        # Filtro por tipo de víctima si se menciona específicamente
        vic_col = COLS["victima"]
        for vic_type in ["Peaton", "Ciclista", "Motociclista"]:
            if vic_type.lower() in q_lower or (vic_type == "Peaton" and "peatón" in q_lower):
                gdf = gdf[gdf[vic_col].str.contains(vic_type[:4], case=False, na=False)]
                applied_filters.append(f"Víctima: {vic_type}")
                break

        if gdf.empty:
            return {
                "respuesta": f"No se encontraron datos de población vulnerable para los filtros aplicados: {', '.join(applied_filters)}.",
                "hide_visuals": True
            }

        # 2. ESTADÍSTICAS
        stats = self._compute_vulnerability_stats(gdf)
        context_text = f"Filtros aplicados: {', '.join(applied_filters) if applied_filters else 'Ninguno'}\n"
        context_text += self._build_context(stats)

        # 3. SÍNTESIS LLM
        respuesta_llm = self._ask_llm(
            prompt=f"Analiza la vulnerabilidad poblacional y responde de forma lógica y concisa a: {query}",
            context=context_text
        )

        return {
            "agente":       self.NAME,
            "respuesta":    respuesta_llm,
            "intent":       "vulnerable",
            "map_title":    f"Población Vulnerable: {', '.join(applied_filters) if applied_filters else 'Peatones y Ciclistas'}",
            "gdf_analyzed": gdf,
            "stats":        stats,
            "group_col":    COLS["localidad"]
        }

    def _compute_vulnerability_stats(self, gdf: gpd.GeoDataFrame) -> dict:
        stats = {}
        victima_col   = COLS["victima"]
        localidad_col = COLS["localidad"]
        gravedad_col  = COLS["gravedad"]

        if victima_col not in gdf.columns:
            return {"error": "Columna de tipo de víctima no encontrada"}

        # Frecuencia por tipo de víctima
        vic_freq = gdf[victima_col].value_counts()
        stats["victimas_frecuencia"] = vic_freq.to_dict()
        stats["total"] = len(gdf)

        # Gravedad media por tipo de víctima
        if "gravedad_num" in gdf.columns:
            grav_vic = (gdf.groupby(victima_col)["gravedad_num"]
                        .mean().sort_values(ascending=False)
                        .round(2).to_dict())
            stats["gravedad_por_victima"] = grav_vic

            # % de fatalidades por tipo
            muertos = gdf[gdf["gravedad_num"] == 3]
            if len(muertos) > 0:
                fat_vic = muertos[victima_col].value_counts()
                stats["fatalidades_por_victima"] = fat_vic.to_dict()

        # Localidades con más víctimas vulnerables (peatones + ciclistas)
        if localidad_col in gdf.columns:
            vuln_mask = gdf[victima_col].str.contains("Peat|Cicl", case=False, na=False)
            vuln_local = (gdf[vuln_mask].groupby(localidad_col)
                          .size().sort_values(ascending=False)
                          .head(8).to_dict())
            stats["localidades_mayor_vulnerabilidad"] = vuln_local

        # Score de vulnerabilidad por zona
        stats["perfiles_vulnerabilidad"] = {
            k: v["razon"] for k, v in VULNERABILITY_PROFILES.items()
        }

        # Horas de mayor riesgo para peatones
        if "hora" in gdf.columns:
            try:
                gdf_h = gdf.copy()
                gdf_h["hora_int"] = gdf_h["hora"].str.split(":").str[0].astype(int)
                peat_mask = gdf_h[victima_col].str.contains("Peat", case=False, na=False)
                if peat_mask.sum() > 0:
                    stats["horas_riesgo_peatones"] = (
                        gdf_h[peat_mask].groupby("hora_int").size()
                        .sort_values(ascending=False).head(5).to_dict()
                    )
            except Exception:
                pass

        # Porcentaje de accidentes por tipo de víctima
        stats["pct_por_victima"] = {
            k: round(v / stats["total"] * 100, 1)
            for k, v in stats["victimas_frecuencia"].items()
        }

        return stats

    def _build_context(self, stats: dict) -> str:
        if "error" in stats:
            return f"Error en datos: {stats['error']}"

        lines = ["=== ANÁLISIS DE VULNERABILIDAD POBLACIONAL — BOGOTÁ ===\n"]
        lines.append(f"Total accidentes analizados: {stats.get('total', 0):,}\n")

        if "victimas_frecuencia" in stats:
            lines.append("Distribución de víctimas:")
            for vic, cnt in stats["victimas_frecuencia"].items():
                pct = stats.get("pct_por_victima", {}).get(vic, 0)
                lines.append(f"  • {vic}: {cnt:,} ({pct}%)")

        if "gravedad_por_victima" in stats:
            lines.append("\nGravedad promedio por tipo de víctima (1=daños, 2=herido, 3=muerto):")
            for vic, g in stats["gravedad_por_victima"].items():
                lines.append(f"  • {vic}: {g:.2f}")

        if "fatalidades_por_victima" in stats:
            lines.append("\nFatalidades (muertes) por tipo de víctima:")
            for vic, cnt in stats["fatalidades_por_victima"].items():
                lines.append(f"  • {vic}: {cnt:,} muertos")

        if "localidades_mayor_vulnerabilidad" in stats:
            lines.append("\nLocalidades con más peatones y ciclistas accidentados:")
            for loc, cnt in stats["localidades_mayor_vulnerabilidad"].items():
                lines.append(f"  • {loc}: {cnt:,}")

        if "horas_riesgo_peatones" in stats:
            lines.append("\nHoras de mayor riesgo para peatones:")
            for h, cnt in stats["horas_riesgo_peatones"].items():
                lines.append(f"  • {h:02d}:00h — {cnt:,} atropellos")

        if "perfiles_vulnerabilidad" in stats:
            lines.append("\nPerfiles de vulnerabilidad:")
            for vic, razon in stats["perfiles_vulnerabilidad"].items():
                lines.append(f"  • {vic}: {razon}")

        return "\n".join(lines)
