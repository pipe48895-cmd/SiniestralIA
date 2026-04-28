"""
Agente 4 — Priorización en el Plan de Ordenamiento (PO)
Responde: ¿Cómo priorizar en el PO la gestión del riesgo de accidentes?
Genera un score ponderado por zona y sugiere acciones PO.
"""
import pandas as pd
import geopandas as gpd
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from agents.base_agent import BaseAgent
from config import COLS, PRIORITY_WEIGHTS


class PriorityAgent(BaseAgent):
    NAME = "PriorityAgent"




    def run(self, query: str, data: dict = None) -> dict:
        gdf: gpd.GeoDataFrame = data.get("siniestros") if data else None
        if gdf is None or gdf.empty:
            return {"respuesta": "No cuento con información de siniestros para priorizar acciones del POT.", "hide_visuals": True}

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

        # 2. CÁLCULOS
        priority_df = self._compute_priority_matrix(gdf)
        stats = {"matriz_prioridad": priority_df.to_dict("records") if priority_df is not None else []}
        context_text = f"Filtros aplicados: {', '.join(applied_filters) if applied_filters else 'Ninguno'}\n"
        context_text += self._build_context(priority_df)

        # 3. SÍNTESIS LLM
        respuesta_llm = self._ask_llm(
            prompt=f"Basado en la matriz de priorización del POT, responde lógicamente a: {query}",
            context=context_text
        )

        return {
            "agente":          self.NAME,
            "respuesta":       respuesta_llm,
            "intent":          "priority",
            "map_title":       f"Priorización POT: {', '.join(applied_filters) if applied_filters else 'Zonas Críticas'}",
            "gdf_analyzed":    gdf,
            "priority_df":     priority_df,
            "stats":           stats,
            "group_col":       COLS["localidad"]
        }

    def _compute_priority_matrix(self, gdf: gpd.GeoDataFrame) -> pd.DataFrame:
        """
        Calcula el score de priorización ponderado por zona.
        Score = w1*frecuencia + w2*gravedad + w3*vulnerabilidad + w4*estado_via
        """
        localidad_col = COLS["localidad"]
        victima_col   = COLS["victima"]

        if localidad_col not in gdf.columns:
            return None

        agg = gdf.groupby(localidad_col).agg(
            n_accidentes    =("gravedad_num", "count"),
            gravedad_media  =("gravedad_num", "mean"),
        ).reset_index()

        # Normalizar frecuencia [0-1]
        agg["frec_norm"] = agg["n_accidentes"] / agg["n_accidentes"].max()

        # Normalizar gravedad [0-1]
        agg["grav_norm"] = (agg["gravedad_media"] - 1) / 2

        # Vulnerabilidad: % peatones + ciclistas en la zona
        if victima_col in gdf.columns:
            vuln = (gdf[gdf[victima_col].str.contains("Peat|Cicl", case=False, na=False)]
                    .groupby(localidad_col).size().reset_index(name="n_vuln"))
            agg = agg.merge(vuln, on=localidad_col, how="left").fillna(0)
            agg["vuln_norm"] = agg["n_vuln"] / agg["n_vuln"].max().clip(lower=1)
        else:
            agg["vuln_norm"] = 0.5  # Default si no hay datos

        # Estado de vía: proxy inverso (más accidentes → peor estado vía)
        agg["via_norm"] = agg["frec_norm"]  # Simplificado; mejorar con malla vial real

        # Score ponderado final
        w = PRIORITY_WEIGHTS
        agg["score_po"] = (
            agg["frec_norm"]  * w["frecuencia_accidentes"] +
            agg["grav_norm"]  * w["gravedad_promedio"]     +
            agg["vuln_norm"]  * w["vulnerabilidad_pob"]    +
            agg["via_norm"]   * w["estado_via"]
        )

        # Clasificar prioridad
        def classify(s):
            if s >= 0.7: return "CRÍTICA"
            if s >= 0.5: return "ALTA"
            if s >= 0.3: return "MEDIA"
            return "BAJA"

        agg["prioridad_po"] = agg["score_po"].map(classify)

        # Instrumento PO sugerido
        def suggest_instrument(row):
            if row["prioridad_po"] == "CRÍTICA":
                return "Proyecto de Infraestructura Vial + Equipamiento Emergencias"
            if row["prioridad_po"] == "ALTA":
                return "Zona de Gestión y Recuperación Vial (ZGRV)"
            if row["prioridad_po"] == "MEDIA":
                return "Mejoramiento de Espacio Público Peatonal"
            return "Señalización y campaña educativa"

        agg["instrumento_po"] = agg.apply(suggest_instrument, axis=1)

        return (agg[[localidad_col, "n_accidentes", "gravedad_media", "score_po",
                      "prioridad_po", "instrumento_po"]]
                .sort_values("score_po", ascending=False)
                .round({"gravedad_media": 2, "score_po": 3}))

    def _build_context(self, df: pd.DataFrame) -> str:
        if df is None or len(df) == 0:
            return "No hay datos suficientes para calcular la matriz de priorización."

        localidad_col = COLS["localidad"]
        lines = ["=== MATRIZ DE PRIORIZACIÓN PO — BOGOTÁ ===\n"]
        lines.append(f"{'Localidad':<20} {'Accidentes':>12} {'G.Media':>8} {'Score':>7} {'Prioridad':<10} {'Instrumento PO'}")
        lines.append("-" * 90)

        for _, row in df.head(15).iterrows():
            lines.append(
                f"{str(row[localidad_col]):<20} "
                f"{int(row['n_accidentes']):>12,} "
                f"{row['gravedad_media']:>8.2f} "
                f"{row['score_po']:>7.3f} "
                f"{row['prioridad_po']:<10} "
                f"{row['instrumento_po']}"
            )

        # Resumen por categoría
        summary = df.groupby("prioridad_po").size().to_dict()
        lines.append(f"\nResumen: {summary}")
        lines.append(f"\nPesos del modelo: Frecuencia={PRIORITY_WEIGHTS['frecuencia_accidentes']}, "
                     f"Gravedad={PRIORITY_WEIGHTS['gravedad_promedio']}, "
                     f"Vulnerabilidad={PRIORITY_WEIGHTS['vulnerabilidad_pob']}, "
                     f"Estado vía={PRIORITY_WEIGHTS['estado_via']}")

        return "\n".join(lines)
