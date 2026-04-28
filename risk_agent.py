"""
Agente 1 — Análisis de Zonas de Riesgo
Responde: ¿Qué zona tiene mayor probabilidad de ocurrencia de un accidente?
"""
import pandas as pd
import geopandas as gpd
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from agents.base_agent import BaseAgent
from config import COLS


class RiskAgent(BaseAgent):
    NAME = "RiskAgent"

    def run(self, query: str, data: dict = None) -> dict:
        """
        CONDUCTO REGULAR:
        1. Filtro Año y Actor Vial (Peatón).
        2. Sobreposición con Capa de Sectores.
        3. Identificación de POIs a 20m.
        4. Respuesta Completa.
        """
        gdf: gpd.GeoDataFrame = data.get("siniestros") if data else None
        sectores_gdf: gpd.GeoDataFrame = data.get("sectors")
        pois_gdf: gpd.GeoDataFrame = data.get("pois")

        if gdf is None or gdf.empty:
            return {"respuesta": "No hay base de datos de siniestros.", "hide_visuals": True}

        # --- PASO 1: FILTRO ---
        q_lower = query.lower()
        # Año (ej: 2018)
        import re
        year_match = re.search(r'\b(201[5-9]|202[0-5])\b', q_lower)
        year = int(year_match.group(1)) if year_match else 2018
        
        # Actor Vial - Búsqueda flexible
        actor_map = {
            "peaton": ["peaton", "peatón"],
            "ciclista": ["ciclista", "bici"],
            "moto": ["moto", "motociclista"],
            "conductor": ["conductor"],
            "pasajero": ["pasajero"]
        }
        
        target_actor = "Peatón" # Default
        for key, keywords in actor_map.items():
            if any(k in q_lower for k in keywords):
                target_actor = key
                break

        # Filtrado con normalización de strings
        victima_col = COLS["victima"]
        gdf[victima_col] = gdf[victima_col].astype(str).str.lower()
        df_filtered = gdf[
            (gdf["anio"] == year) & 
            (gdf[victima_col].str.contains(target_actor, na=False))
        ]
        
        if df_filtered.empty:
            return {
                "respuesta": f"No se encontraron hechos reales para el actor vial '{target_actor}' en el año {year}. Por favor verifica los filtros.",
                "hide_visuals": True
            }

        # --- PASO 2: SOBREPOSICIÓN DE SECTORES ---
        from tools.analysis_utils import get_top_sectors
        top_sectores = get_top_sectors(df_filtered, sectores_gdf)

        # --- PASO 3: INFRAESTRUCTURA (20m) Y POIs ---
        stats_poi = {}
        poi_details = []
        if pois_gdf is not None and not pois_gdf.empty:
            df_utm = df_filtered.to_crs(epsg=32618)
            pois_utm = pois_gdf.to_crs(epsg=32618)
            joined_poi = gpd.sjoin_nearest(df_utm, pois_utm, max_distance=20)
            if not joined_poi.empty:
                stats_poi = joined_poi["poi_type"].value_counts().to_dict()
                # Detalle de POIs reales para el contexto
                poi_details = joined_poi[["name", "poi_type"]].drop_duplicates().head(5).to_dict('records')

        # Cámaras y Semáforos
        infra_stats = {"camaras": 0, "semaforos": 0}
        camaras_gdf = data.get("camaras")
        semaforos_gdf = data.get("semaforos")
        
        if camaras_gdf is not None:
            c_utm = camaras_gdf.to_crs(epsg=32618)
            j_c = gpd.sjoin_nearest(df_filtered.to_crs(epsg=32618), c_utm, max_distance=50)
            infra_stats["camaras"] = len(j_c)
        if semaforos_gdf is not None:
            s_utm = semaforos_gdf.to_crs(epsg=32618)
            j_s = gpd.sjoin_nearest(df_filtered.to_crs(epsg=32618), s_utm, max_distance=30)
            infra_stats["semaforos"] = len(j_s)

        # --- PASO 4: CLIMA HISTÓRICO (Cruce Exacto) ---
        from tools.weather_historical import get_cached_weather
        weather_df, weather_stats = get_cached_weather(df_filtered)

        # --- PASO 5: ESTUDIO DEMOGRÁFICO REAL (Edad y Sexo) ---
        demo_stats = {}
        if "demografia" in data and data["demografia"] is not None:
            ids_filtered = df_filtered["CODIGO_ACCIDENTE"].unique()
            demo_filtered = data["demografia"][data["demografia"]["CODIGO_ACCIDENTE"].isin(ids_filtered)]
            
            if not demo_filtered.empty:
                # SEXO: Porcentajes exactos
                sexo_counts = demo_filtered["SEXO"].value_counts(normalize=True)
                sexo_str = ", ".join([f"{k}: {v*100:.1f}%" for k, v in sexo_counts.items()])
                
                # EDAD: Rangos y Promedio real
                avg_age = demo_filtered["EDAD"].mean()
                top_range = demo_filtered["EDAD"].apply(lambda x: f"{(int(x)//10)*10}s").mode().iloc[0]
                
                demo_stats = {
                    "sexo_predominante": sexo_str,
                    "edad_promedio": round(avg_age, 1),
                    "rango_etario": top_range,
                    "total_actores": len(demo_filtered)
                }

        # --- PASO 6: CONSTRUCCIÓN DEL CONTEXTO DE VERDAD ---
        stats = {
            "total_registros": len(df_filtered),
            "top_sectores": top_sectores,
            "proximidad_poi": stats_poi,
            "poi_detalles": poi_details,
            "infraestructura": infra_stats,
            "clima_historico": weather_stats,
            "demografia": demo_stats,
            "filtros": {"anio": year, "actor": target_actor.capitalize()}
        }
        
        context = self._build_conducto_regular_context(stats)

        # --- PASO 7: RESPUESTA BASADA ESTRICTAMENTE EN EVIDENCIA ---
        prompt_final = (
            f"Query: {query}\n"
            f"DATOS REALES DEL DATASET: {context}\n"
            f"INSTRUCCIÓN CRÍTICA: Eres un científico de datos senior. Tu respuesta DEBE basarse 100% en los DATOS REALES arriba proporcionados. "
            f"Responde la pregunta de forma concisa (máximo 2 párrafos). "
            f"Incluye obligatoriamente: 1) El % exacto por sexo, 2) La edad promedio/rango y 3) Los nombres de los 3 sectores con más accidentes. "
            f"NO uses ejemplos. NO uses encabezados numerados. Responde de forma fluida y técnica."
        )
        
        respuesta_llm = self._ask_llm(
            prompt=prompt_final,
            context=context
        )

        return {
            "agente": self.NAME,
            "respuesta": respuesta_llm,
            "intent": "risk",
            "stats": stats,
            "gdf_analyzed": df_filtered,
            "group_col": "nombre_sector"
        }

    def _build_conducto_regular_context(self, stats: dict) -> str:
        """Crea un contexto de hechos puro para el LLM."""
        f = stats["filtros"]
        sectores = ", ".join([f"{s['sector']} ({s['accidentes']} casos)" for s in stats["top_sectores"]])
        
        infra = stats.get("infraestructura", {})
        poi_list = [f"{p['name']} ({p['poi_type']})" for p in stats.get("poi_detalles", [])[:5]]
        poi_str = ", ".join(poi_list) if poi_list else "Sin infraestructura de interes detectada"

        clima = stats.get("clima_historico", {})
        clima_resumen = ", ".join([f"{k} ({v} casos)" for k, v in clima.get("accidentes_por_condicion", {}).items()])

        demo = stats.get("demografia", {})
        demo_str = f"Sexo: {demo.get('sexo_predominante')}. Promedio Edad: {demo.get('edad_promedio')}. Rango: {demo.get('rango_etario')}." if demo else "Sin datos demograficos"

        context = (
            f"HECHOS REALES EN BOGOTÁ (Año {f['anio']}, Actor {f['actor']}):\n"
            f"- TOTAL SINIESTROS: {stats['total_registros']} registros reales.\n"
            f"- SECTORES CRÍTICOS: {sectores}.\n"
            f"- POIs CERCANOS: {poi_str}.\n"
            f"- CLIMA: {clima_resumen}.\n"
            f"- POBLACIÓN: {demo_str}."
        )
        return context
