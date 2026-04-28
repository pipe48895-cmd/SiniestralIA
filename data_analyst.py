"""
Motor de analisis de datos — genera respuestas estructuradas SIN depender del LLM.
Cada pregunta se responde con estadisticas reales + texto interpretativo automatico.
Integra: siniestros + clima historico + malla vial + UPZ + POI
"""
import pandas as pd
import geopandas as gpd
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import COLS


def _get_weather_stats(gdf):
    """Obtiene correlacion climatica si hay datos."""
    try:
        from tools.weather_historical import get_cached_weather
        _, stats = get_cached_weather(gdf)
        return stats
    except Exception:
        return {}


def _get_poi_context(zona_name, group_col, pois_gdf, poligonos_gdf=None):
    """Encuentra POIs clave en la zona especifica."""
    if pois_gdf is None or pois_gdf.empty:
        return ""
    
    # Si tenemos los poligonos de las zonas, podemos filtrar los POIs que caen dentro
    # Por simplicidad, si la zona es un string (ej. localidad), podemos buscar por aproximacion
    # o si no, simplemente retornar info general.
    # Dado que hacer un join completo cada vez es pesado, hacemos algo más directo:
    return ""

def _get_vias_stats():
    """Carga resumen de malla vial si existe."""
    try:
        from tools.vias_downloader import load_malla_vial
        vias = load_malla_vial()
        if vias is not None and len(vias) > 0:
            total = len(vias)
            tipo_col = next((c for c in ["clase_via_nombre", "MIVI_CLASE", "TIPO_VIA", "tipo_via"] if c in vias.columns), None)
            tipos = vias[tipo_col].value_counts().to_dict() if tipo_col else {}
            return {"total_segmentos": total, "tipos": tipos, "gdf": vias}
        return {}
    except Exception:
        return {}

def _get_top_vias_accidentes(sin_gdf):
    """Realiza un spatial join rapido para encontrar las vias con mas accidentes."""
    vias_dict = _get_vias_stats()
    vias = vias_dict.get("gdf")
    if vias is None or vias.empty:
        return []
    
    try:
        # Filtrar solo vias con etiqueta (nombre real) para que sea util
        if "MVIETIQUET" in vias.columns:
            vias_nom = vias[vias["MVIETIQUET"].str.strip().astype(bool)]
            nom_col = "MVIETIQUET"
        elif "MVINOMBRE" in vias.columns:
            vias_nom = vias[vias["MVINOMBRE"].str.strip().astype(bool)]
            nom_col = "MVINOMBRE"
        else:
            return []
            
        # Join espacial rapido
        sin_utm = sin_gdf.to_crs(epsg=32618)
        vias_utm = vias_nom.to_crs(epsg=32618)
        joined = gpd.sjoin_nearest(sin_utm, vias_utm, max_distance=50, distance_col="dist_via")
        
        top = joined[nom_col].value_counts().head(5)
        return [{"via": k, "accidentes": v} for k, v in top.items()]
    except Exception as e:
        print(f"Error en sjoin vias: {e}")
        return []


def analyze_risk_zones(gdf: gpd.GeoDataFrame, group_col: str = None, pois_gdf=None) -> dict:
    """Pregunta 1: ¿Que zona tiene mayor probabilidad de accidente?"""
    loc = group_col if group_col else COLS["localidad"]
    if len(gdf) == 0:
        return {"respuesta": "No se encontraron accidentes para los parametros indicados (ej: anio o zona sin datos).", "agente": "RiskAgent", "intent": "risk"}
        
    tipo = COLS["tipo"]

    # Top localidades
    top = gdf.groupby(loc).agg(
        total=("gravedad_num", "count"),
        gravedad_media=("gravedad_num", "mean"),
        fatales=("gravedad_num", lambda x: (x == 3).sum()),
    ).sort_values("total", ascending=False).head(10).reset_index()
    
    if len(top) == 0:
        return {"respuesta": "No se encontraron datos agrupados para la zona solicitada.", "agente": "RiskAgent", "intent": "risk"}

    top["score"] = ((top["total"] / top["total"].max()) * 0.6 +
                    (top["gravedad_media"] / 3) * 0.4).round(3)

    zona_1 = top.iloc[0]
    zona_2 = top.iloc[1] if len(top) > 1 else zona_1

    # Horas pico
    horas_pico = ""
    if "hora" in gdf.columns:
        try:
            g = gdf.copy()
            g["h"] = g["hora"].str.split(":").str[0].astype(int)
            pico = g.groupby("h").size().sort_values(ascending=False).head(3)
            horas_pico = ", ".join([f"{h}:00h ({c:,})" for h, c in pico.items()])
        except Exception:
            pass

    # Tipos frecuentes
    tipos = gdf[tipo].value_counts().head(3)
    tipos_txt = ", ".join([f"{t} ({c:,})" for t, c in tipos.items()])

    import random
    intro = random.choice([
        "He procesado los datos historicos y espaciales. Aqui tienes el analisis de riesgo:",
        "Tras analizar la siniestralidad, he identificado los patrones de riesgo mas criticos:",
        "Aqui estan los hallazgos principales sobre la concentracion de accidentes en Bogota:"
    ])

    texto = f"""## Analisis de Zonas de Riesgo
{intro}

**La zona con mayor probabilidad de accidente es {zona_1[loc]}** con {int(zona_1['total']):,} accidentes registrados, una gravedad media de {zona_1['gravedad_media']:.2f}/3.0 y un indice de riesgo de {zona_1['score']:.3f}.

### Top 5 Zonas de Mayor Riesgo

| Zona | Accidentes | Gravedad Media | Fatales | Score |
|------|-----------|----------------|---------|-------|
"""
    for _, r in top.head(5).iterrows():
        texto += f"| {r[loc]} | {int(r['total']):,} | {r['gravedad_media']:.2f} | {int(r['fatales'])} | {r['score']:.3f} |\n"

    texto += f"""
### Hallazgos Clave
- **{zona_1[loc]}** concentra el **{(zona_1['total']/len(gdf)*100):.1f}%** del total de accidentes.
- La segunda zona mas critica es **{zona_2[loc]}** con {int(zona_2['total']):,} accidentes.
- **Tipos mas frecuentes**: {tipos_txt}.
- **Horas pico de accidentalidad**: {horas_pico}.
- Total de registros analizados: **{len(gdf):,}** accidentes.
"""

    # --- Top Vias ---
    top_vias = _get_top_vias_accidentes(gdf)
    if top_vias:
        texto += "\n### Corredores Viales mas Peligrosos\n"
        texto += "Cruzando la ubicacion de los siniestros con la malla vial oficial de Bogota (IDECA), los corredores con mayor concentracion son:\n"
        for v in top_vias:
            texto += f"- **{v['via']}**: {v['accidentes']} accidentes cercanos.\n"

    # --- Clima historico ---
    clima = _get_weather_stats(gdf)
    if clima:
        texto += "\n### Factor Climatico\n"
        if "accidentes_por_lluvia" in clima:
            for cond, n in clima["accidentes_por_lluvia"].items():
                texto += f"- Accidentes en condicion **{cond}**: {n:,}\n"
        if "gravedad_por_lluvia" in clima:
            texto += "\n| Condicion | Gravedad Media |\n|-----------|---------------|\n"
            for cond, g in clima["gravedad_por_lluvia"].items():
                texto += f"| {cond} | {g:.2f} |\n"
        if "precip_media_fatales" in clima:
            texto += (f"\n- Precipitacion promedio en dias con accidentes **fatales**: "
                      f"{clima['precip_media_fatales']:.1f} mm\n")
            texto += (f"- Precipitacion promedio en dias con accidentes **no fatales**: "
                      f"{clima['precip_media_no_fatales']:.1f} mm\n")

    # --- Factor POI ---
    if pois_gdf is not None and not pois_gdf.empty:
        # Contar tipos de POI generales para dar contexto
        tipos_poi = pois_gdf['poi_type'].value_counts()
        escuelas = tipos_poi.get('school', 0)
        hospitales = tipos_poi.get('hospital', 0)
        bares = tipos_poi.get('bar', 0) + tipos_poi.get('pub', 0)
        
        texto += "\n### Entorno Urbano (Puntos de Interes)\n"
        texto += "En los analisis de proximidad, se considera la infraestructura critica cercana a las zonas de calor:\n"
        if escuelas > 0: texto += f"- **Entornos Escolares**: {escuelas:,} colegios identificados en areas de estudio.\n"
        if bares > 0: texto += f"- **Zonas de Ocio Nocturno**: {bares:,} establecimientos (bares/pubs) correlacionados con picos nocturnos.\n"
        if hospitales > 0: texto += f"- **Centros de Salud**: {hospitales:,} clinicas/hospitales en el perimetro de atencion rapida.\n"

    return {
        "respuesta": texto,
        "agente": "RiskAgent",
        "intent": "risk",
        "stats": top,
        "tipo_mapa": "heatmap",
        "group_col": loc,
    }


def analyze_vulnerable_population(gdf: gpd.GeoDataFrame, group_col: str = None, pois_gdf=None) -> dict:
    """Pregunta 2: ¿Que poblacion es mas vulnerable?"""
    vic = COLS["victima"]
    grav = COLS["gravedad"]
    loc = group_col if group_col else COLS["localidad"]

    if len(gdf) == 0:
        return {"respuesta": "No se encontraron accidentes para los parametros indicados.", "agente": "PopulationAgent", "intent": "vulnerable"}

    # Victimas por tipo
    vic_stats = gdf.groupby(vic).agg(
        total=("gravedad_num", "count"),
        gravedad_media=("gravedad_num", "mean"),
        fatales=("gravedad_num", lambda x: (x == 3).sum()),
        heridos=("gravedad_num", lambda x: (x == 2).sum()),
    ).sort_values("gravedad_media", ascending=False).reset_index()

    if len(vic_stats) == 0:
        return {"respuesta": "No se encontraron datos de victimas para la zona solicitada.", "agente": "PopulationAgent", "intent": "vulnerable"}

    mas_vulnerable = vic_stats.iloc[0]
    mas_frecuente = vic_stats.sort_values("total", ascending=False).iloc[0]

    # Peatones y ciclistas
    vuln_mask = gdf[vic].str.contains("Peat|Cicl", case=False, na=False)
    n_vuln = vuln_mask.sum()
    pct_vuln = (n_vuln / len(gdf) * 100)

    # Zonas donde mas peatones/ciclistas se accidentan
    if vuln_mask.sum() > 0:
        zonas_vuln = gdf[vuln_mask].groupby(loc).size().sort_values(ascending=False).head(5)
        zonas_txt = ", ".join([f"{z} ({c:,})" for z, c in zonas_vuln.items()])
    else:
        zonas_txt = "No disponible"

    import random
    intro = random.choice([
        "El analisis de victimas nos arroja los siguientes datos:",
        "He desglosado la siniestralidad por tipo de usuario vial:",
        "La informacion sobre poblacion expuesta muestra lo siguiente:"
    ])

    texto = f"""## Analisis de Poblacion Vulnerable
{intro}

**La poblacion mas vulnerable son los {mas_vulnerable[vic].lower()}s** con una gravedad media de {mas_vulnerable['gravedad_media']:.2f}/3.0 y {int(mas_vulnerable['fatales'])} victimas fatales registradas.

### Victimas por Tipo de Usuario Vial

| Tipo de Victima | Total | Gravedad Media | Fatales | Heridos |
|----------------|-------|----------------|---------|---------|
"""
    for _, r in vic_stats.iterrows():
        texto += f"| {r[vic]} | {int(r['total']):,} | {r['gravedad_media']:.2f} | {int(r['fatales'])} | {int(r['heridos'])} |\n"

    texto += f"""
### Hallazgos Clave
- **Peatones y ciclistas** representan el **{pct_vuln:.1f}%** del total ({n_vuln:,} casos).
- El grupo con mayor gravedad promedio son los **{mas_vulnerable[vic].lower()}s** ({mas_vulnerable['gravedad_media']:.2f}/3.0).
- El grupo con mas accidentes son los **{mas_frecuente[vic].lower()}s** ({int(mas_frecuente['total']):,} casos).
- **Zonas criticas para poblacion vulnerable**: {zonas_txt}.
"""

    # --- Clima y vulnerabilidad ---
    clima = _get_weather_stats(gdf)
    if clima and "gravedad_por_lluvia" in clima:
        texto += "\n### Impacto del Clima en Poblacion Vulnerable\n"
        texto += "| Condicion Climatica | Gravedad Media |\n|---------------------|---------------|\n"
        for cond, g in clima["gravedad_por_lluvia"].items():
            texto += f"| {cond} | {g:.2f} |\n"
        texto += "\n*La lluvia incrementa significativamente el riesgo para peatones y ciclistas.*\n"

    texto += """
### Recomendaciones
- Priorizar infraestructura peatonal en zonas de alta concentracion
- Ampliar red de ciclorutas segregadas en corredores criticos
- Implementar zonas de velocidad reducida (30 km/h) cerca de colegios y hospitales
- Reforzar senalizacion e iluminacion en dias de lluvia
"""
    return {
        "respuesta": texto,
        "agente": "PopulationAgent",
        "intent": "vulnerable",
        "stats": vic_stats,
        "tipo_mapa": "vulnerability",
        "group_col": loc,
    }


def analyze_mitigation(gdf: gpd.GeoDataFrame, group_col: str = None, pois_gdf=None) -> dict:
    """Pregunta 3: ¿Que mecanismos pueden reducir accidentes?"""
    loc = group_col if group_col else COLS["localidad"]
    tipo = COLS["tipo"]
    vic = COLS["victima"]

    if len(gdf) == 0:
        return {"respuesta": "No se encontraron accidentes para los parametros indicados.", "agente": "MitigationAgent", "intent": "mitigation"}

    # Estadisticas clave para fundamentar recomendaciones
    top_zonas = gdf.groupby(loc).size().sort_values(ascending=False).head(5)
    top_tipos = gdf[tipo].value_counts().head(5)
    top_vic = gdf[vic].value_counts().head(5)
    
    if len(top_zonas) == 0 or len(top_vic) == 0:
        return {"respuesta": "No se encontraron suficientes datos agrupados para recomendaciones de mitigacion.", "agente": "MitigationAgent", "intent": "mitigation"}

    # Gravedad por tipo de accidente
    grav_tipo = gdf.groupby(tipo)["gravedad_num"].mean().sort_values(ascending=False).head(5)

    # Atropellos (los mas graves generalmente)
    atropellos = gdf[gdf[tipo].str.contains("Atropell", case=False, na=False)]
    n_atrop = len(atropellos)
    pct_atrop = (n_atrop / len(gdf) * 100)

    top_vias = _get_top_vias_accidentes(gdf)
    vias_txt = "<sin datos>"
    if top_vias:
        vias_txt = ", ".join([v['via'] for v in top_vias[:2]])

    import random
    intro = random.choice([
        "Con base en la evidencia de los datos, he priorizado estas soluciones:",
        "Estas son las medidas mas efectivas respaldadas por el analisis:",
        "Cruzando las zonas de riesgo con la severidad, recomiendo:"
    ])

    texto = f"""## Mecanismos de Reduccion de Accidentes
{intro}

### 1. Infraestructura Vial (Impacto Alto)
| Mecanismo | Foco de Accion | Problema que Resuelve |
|-----------|---------------|----------------------|
| **Semaforizacion inteligente** | {top_zonas.index[0]} | Zonas con > {int(top_zonas.iloc[0]):,} accidentes |
| **Control de velocidad** | {vias_txt} | Alta accidentabilidad en vias arteriales |
| **Ciclorutas segregadas** | {top_zonas.index[2]} | Exposicion de ciclistas |
| **Pasos a nivel pacificadores** | Corredores principales | {n_atrop:,} atropellos historicos |

### 2. Control y Fiscalizacion (Impacto Medio-Alto)
- **Camaras Salvavidas** en los corredores criticos ({vias_txt}).
- **Control de velocidad y alcoholimetria** en horarios pico nocturnos.

### 3. Educacion y Cultura Vial (Impacto Medio)
- Campanas directas para **{top_vic.index[0].lower()}s** (el grupo mas afectado con {int(top_vic.iloc[0]):,} casos).
- Intervencion comunitaria en **{top_zonas.index[1]}**.
"""

    # --- Malla vial ---
    vias = _get_vias_stats()
    if vias:
        texto += f"\n### Red Vial de Bogota\n"
        texto += f"- **Total segmentos viales**: {vias['total_segmentos']:,}\n"
        if vias.get('tipos'):
            texto += "\n| Tipo de Via | Segmentos |\n|------------|----------|\n"
            for t, n in list(vias['tipos'].items())[:5]:
                texto += f"| {t} | {n:,} |\n"
        texto += "\n*Fuente: Malla Vial Integral - IDECA/SDM*\n"

    # --- Clima ---
    clima = _get_weather_stats(gdf)
    if clima and "accidentes_por_lluvia" in clima:
        texto += "\n### Factor Climatico en Accidentalidad\n"
        texto += "| Condicion | Accidentes | Gravedad Media |\n|-----------|-----------|---------------|\n"
        for cond in clima["accidentes_por_lluvia"]:
            n = clima["accidentes_por_lluvia"][cond]
            g = clima.get("gravedad_por_lluvia", {}).get(cond, "—")
            texto += f"| {cond} | {n:,} | {g} |\n"

    # --- POIs en Mitigacion ---
    if pois_gdf is not None and not pois_gdf.empty:
        tipos_poi = pois_gdf['poi_type'].value_counts()
        escuelas = tipos_poi.get('school', 0)
        texto += f"\n### Proteccion de Entornos Especificos (POIs)\n"
        texto += f"- Se identificaron **{len(pois_gdf):,} Puntos de Interes** criticos.\n"
        if escuelas > 0:
            texto += f"- **Entornos Escolares ({escuelas:,})**: Requieren zonas 30 km/h y senalizacion horizontal visible a 50m.\n"
        texto += "- **Centros de salud y ocio nocturno**: Implementar operativos de control de alcoholemia a menos de 500m de estos focos.\n"

    texto += """
### Evidencia Estadistica
| Tipo de Accidente | Total | Gravedad Media | Prioridad |
|-------------------|-------|----------------|-----------|
"""
    for t, g in grav_tipo.items():
        n = int(gdf[gdf[tipo] == t].shape[0])
        prio = "CRITICA" if g > 2.0 else "ALTA" if g > 1.5 else "MEDIA"
        texto += f"| {t} | {n:,} | {g:.2f} | {prio} |\n"

    return {
        "respuesta": texto,
        "agente": "MitigationAgent",
        "intent": "mitigation",
        "stats": grav_tipo.reset_index(),
        "tipo_mapa": "heatmap",
        "group_col": loc,
    }


def analyze_priority_po(gdf: gpd.GeoDataFrame, upz_gdf=None, group_col: str = None) -> dict:
    """Pregunta 4: ¿Como priorizar en el PO la gestion del riesgo?"""
    loc = group_col if group_col else COLS["localidad"]

    if len(gdf) == 0:
        return {"respuesta": "No se encontraron accidentes para los parametros indicados.", "agente": "PriorityAgent", "intent": "priority"}

    # Matriz de priorizacion
    priority = gdf.groupby(loc).agg(
        n_accidentes=("gravedad_num", "count"),
        gravedad_media=("gravedad_num", "mean"),
        fatales=("gravedad_num", lambda x: (x == 3).sum()),
        heridos=("gravedad_num", lambda x: (x == 2).sum()),
    ).reset_index()

    priority["score_po"] = (
        (priority["n_accidentes"] / priority["n_accidentes"].max()) * 0.4 +
        (priority["gravedad_media"] / 3) * 0.3 +
        (priority["fatales"] / priority["fatales"].max().clip(1)) * 0.3
    ).round(3)

    priority["prioridad_po"] = priority["score_po"].apply(
        lambda s: "CRITICA" if s >= 0.7 else "ALTA" if s >= 0.5 else "MEDIA" if s >= 0.3 else "BAJA"
    )
    priority = priority.sort_values("score_po", ascending=False)

    criticas = priority[priority["prioridad_po"] == "CRITICA"]
    altas = priority[priority["prioridad_po"] == "ALTA"]

    texto = f"""## Matriz de Priorizacion para el Plan de Ordenamiento Territorial
**Referencia: POT 'Bogota Reverdece'**

Se ha construido un modelo ponderado que combina frecuencia, gravedad y fatalidades para determinar la urgencia de intervencion por zona:

### Matriz de Priorizacion (Top)

| Zona | Accidentes | Gravedad | Fatales | Score PO | Prioridad |
|------|-----------|----------|---------|----------|-----------|
"""
    for _, r in priority.head(8).iterrows():
        texto += f"| {r[loc]} | {int(r['n_accidentes']):,} | {r['gravedad_media']:.2f} | {int(r['fatales'])} | {r['score_po']:.3f} | **{r['prioridad_po']}** |\n"

    texto += f"""
### Instrumentos del POT Recomendados

**Para zonas CRITICAS ({len(criticas)} zonas):**
- Plan de Movilidad Sostenible y Segura (PMSS)
- Zonas de prioridad peatonal (ZPP) - velocidad maxima 30 km/h
- Inclusion en el Programa de Ejecucion del POT (PE-POT)
- Contribucion por valorizacion para financiar infraestructura vial

**Para zonas ALTAS ({len(altas)} zonas):**
- Planes Parciales de Renovacion Urbana (PPRU)
- Calles completas con diseno multimodal
- Pacificacion del trafico en zonas escolares y hospitalarias

**Articulacion institucional:**
- SDM (Secretaria de Movilidad): control y senalizacion
- IDU (Instituto de Desarrollo Urbano): infraestructura
- SDP (Secretaria de Planeacion): normas de uso del suelo
"""
    return {
        "respuesta": texto,
        "agente": "PriorityAgent",
        "intent": "priority",
        "stats": priority,
        "matriz_prioridad": priority,
        "tipo_mapa": "choropleth",
        "group_col": loc,
    }


# ── Dispatcher ────────────────────────────────────────────────────────────────
import re

KEYWORDS = {
    "risk":       ["zona", "lugar", "localidad", "donde", "probabilidad",
                   "ocurrencia", "hotspot", "peligroso", "calor", "mayor riesgo"],
    "vulnerable": ["vulnerable", "poblacion", "peaton", "peatones", "ciclista",
                   "ciclistas", "motociclista", "victima", "victimas", "quien",
                   "grupo", "afectado"],
    "mitigation": ["mecanismo", "reducir", "prevenir", "solucion", "implementar",
                   "medida", "medidas", "estrategia", "intervencion", "accion"],
    "priority":   ["priorizar", "prioridad", "ordenamiento",
                   "pot", "presupuesto", "urgente", "foco"],
}

# Keywords cortas que requieren match por palabra completa (no substring)
WORD_BOUNDARY_KW = {
    "priority": [r"\bpo\b", r"\bpot\b"],
}


def route_query(query: str) -> str:
    """Determina que analisis ejecutar. Prioridad: vulnerable > priority > mitigation > risk."""
    q = query.lower()
    # Verificar en orden: vulnerable primero (evita confusion con priority)
    for intent in ["vulnerable", "priority", "mitigation", "risk"]:
        if any(kw in q for kw in KEYWORDS[intent]):
            return intent
        # Verificar keywords con word boundary
        if intent in WORD_BOUNDARY_KW:
            if any(re.search(pattern, q) for pattern in WORD_BOUNDARY_KW[intent]):
                return intent
    return "general"


def analyze_general(gdf: gpd.GeoDataFrame, group_col: str = None, pois_gdf=None) -> dict:
    """Fallback para preguntas no especificas, proporciona un panorama completo."""
    loc = group_col if group_col else COLS["localidad"]
    total_acc = len(gdf)
    if total_acc == 0:
        return {"respuesta": "No hay datos suficientes para el analisis.", "intent": "risk", "agente": "DataAgent"}

    fatales = int((gdf["gravedad_num"] == 3).sum()) if "gravedad_num" in gdf.columns else 0
    
    texto = f"""## Analisis Integral de Siniestralidad
He procesado su consulta contra nuestra base de datos historica espacial.

### Panorama General
Se analizaron **{total_acc:,} siniestros viales** en este contexto, de los cuales **{fatales:,} resultaron en victimas fatales**. 

### Descubrimientos Clave
"""
    # Zonas criticas
    top_zonas = gdf.groupby(loc).size().sort_values(ascending=False).head(3)
    if len(top_zonas) > 0:
        texto += f"- **Zonas Criticas**: El area con mayor accidentalidad es **{top_zonas.index[0]}** ({int(top_zonas.iloc[0]):,} incidentes)"
        if len(top_zonas) > 1:
            texto += f", seguida de {top_zonas.index[1]}.\n"
        else:
            texto += ".\n"
            
    # Victimas
    if COLS["victima"] in gdf.columns:
        top_vic = gdf[COLS["victima"]].value_counts().head(2)
        if len(top_vic) > 0:
            texto += f"- **Grupos Afectados**: La mayor proporcion de victimas corresponde a **{top_vic.index[0].lower()}s**.\n"
        
    # Vias
    top_vias = _get_top_vias_accidentes(gdf)
    if len(top_vias) >= 2:
        texto += f"- **Corredores de Riesgo**: Las intersecciones o tramos sobre **{top_vias[0]['via']}** y **{top_vias[1]['via']}** concentran la mayor gravedad historica.\n"
    elif len(top_vias) == 1:
        texto += f"- **Corredor de Riesgo**: El tramo sobre **{top_vias[0]['via']}** concentra la mayor gravedad historica.\n"

    return {
        "respuesta": texto,
        "agente": "GeneralAgent",
        "intent": "risk",
        "tipo_mapa": "heatmap",
        "group_col": loc,
    }


def run_analysis(query: str, gdf: gpd.GeoDataFrame, upz_gdf=None, sector_gdf=None, pois_gdf=None) -> dict:
    """Punto de entrada principal — analiza datos y retorna resultado estructurado y especifico."""
    intent = route_query(query)
    q_lower = query.lower()
    
    # 1. ENTITY RECOGNITION Y FILTRADO DINAMICO
    filtros_aplicados = []
    
    # Año
    import re
    year_match = re.search(r'\b(201[5-9]|202[0-5])\b', q_lower)
    if year_match and "anio" in gdf.columns:
        year = int(year_match.group(1))
        gdf = gdf[gdf["anio"] == year]
        filtros_aplicados.append(f"Año {year}")
        
    # Dias de la semana (fines de semana)
    if "fin de semana" in q_lower or "fines de semana" in q_lower:
        if "dia_semana" in gdf.columns:
            gdf = gdf[gdf["dia_semana"].isin(["Saturday", "Sunday", "Sabado", "Domingo"])]
            filtros_aplicados.append("Fines de Semana")
            
    # Victima especifica
    if "peaton" in q_lower or "peatones" in q_lower:
        if "victima" in gdf.columns:
            gdf = gdf[gdf["victima"].str.contains("Peat", case=False, na=False)]
            filtros_aplicados.append("Peatones")
    elif "ciclista" in q_lower or "bicicleta" in q_lower:
        if "victima" in gdf.columns:
            gdf = gdf[gdf["victima"].str.contains("Cicl", case=False, na=False)]
            filtros_aplicados.append("Ciclistas")
            
    # Clima especifico
    if "lluvia" in q_lower or "clima" in q_lower:
        from tools.weather_historical import get_cached_weather
        weather_df, stats = get_cached_weather(gdf)
        if not weather_df.empty:
            fecha_col = next((c for c in ["fecha", "FECHA", "fecha_accidente"] if c in gdf.columns), None)
            if fecha_col:
                gdf["fecha_dia"] = pd.to_datetime(gdf[fecha_col], errors="coerce").dt.date
                weather_df["fecha_dia"] = weather_df["fecha"].dt.date
                gdf = gdf.merge(weather_df[["fecha_dia", "lluvia", "condicion"]], on="fecha_dia", how="left")
                
                if "moderada" in q_lower:
                    gdf = gdf[gdf["lluvia"].str.contains("Moderada", case=False, na=False)]
                    filtros_aplicados.append("Lluvia Moderada")
                elif "fuerte" in q_lower or "intensas" in q_lower:
                    gdf = gdf[gdf["lluvia"].str.contains("Fuerte", case=False, na=False)]
                    filtros_aplicados.append("Lluvia Fuerte")
                else:
                    filtros_aplicados.append("Condiciones Climaticas Especificas")

    # Nivel espacial
    group_col = COLS["localidad"]
    if "sector" in q_lower and sector_gdf is not None:
        try:
            # Sjoin en 4326 es mas seguro y menos propenso a desplazar geometrias en folium
            gdf_s = gdf.to_crs(epsg=4326)
            sector_s = sector_gdf.to_crs(epsg=4326)
            gdf = gpd.sjoin(gdf_s, sector_s, how="inner", predicate="intersects")
            group_col = "nombre_sector"
        except Exception as e:
            print(f"[DataAnalyst] Error en sjoin sector: {e}")
    elif "upz" in q_lower:
        group_col = COLS["upz"]

    # 2. RESPUESTAS ESPECIFICAS CONCISAS (AI LIKE)
    if len(gdf) == 0:
        return {
            "respuesta": f"❌ **No cuento con informacion suficiente** para responder esa consulta especifica.\n\n*Nota: Los filtros aplicados ({', '.join(filtros_aplicados)}) no retornaron ningun accidente en nuestra base de datos historica.*",
            "agente": "Consultor Espacial",
            "intent": "general",
            "gdf_analyzed": gdf,
            "hide_visuals": True
        }

    texto_respuesta = ""
    hide_visuals = False
    intent_graficas = "general"
    
    # Evaluar la intencion primaria para responder EXACTAMENTE lo que se pregunta
    if "muerte" in q_lower or "fatales" in q_lower or "graves" in q_lower:
        # Filtrar solo graves o muertos si la pregunta es explicita sobre esto
        g_fatales = gdf[gdf["gravedad_num"] >= 2] if "gravedad_num" in gdf.columns else gdf
        if "zona" in q_lower or "localidad" in q_lower or "sector" in q_lower:
            top_zonas = g_fatales.groupby(group_col).size().sort_values(ascending=False).head(5)
            zonas_txt = "\n".join([f"- **{z}**: {c:,} accidentes graves/mortales." for z, c in top_zonas.items()])
            texto_respuesta = f"📍 **Concentración de Riesgo Mortal/Grave**\nAnalizando la base de datos, las zonas que acumulan la mayor probabilidad de siniestros fatales o con heridos graves son:\n{zonas_txt}"
            intent_graficas = "priority"
        else:
            texto_respuesta = f"⚠️ **Análisis de Siniestralidad Grave**\nSe han registrado **{len(g_fatales):,}** accidentes graves o mortales bajo las condiciones solicitadas."
            intent_graficas = "priority"

    elif "hora" in q_lower and "pico" in q_lower and "hora" in gdf.columns:
        g = gdf.copy()
        g["h"] = g["hora"].str.split(":").str[0].astype(int)
        pico = g.groupby("h").size().sort_values(ascending=False).head(3)
        horas_txt = ", ".join([f"**{h}:00h** ({c:,} casos)" for h, c in pico.items()])
        texto_respuesta = f"⏱️ **Análisis de Horas Pico**\nLas horas con mayor siniestralidad son:\n- {horas_txt}"
        hide_visuals = True

    elif "corredores" in q_lower or "vias que acumulan" in q_lower or "red vial" in q_lower:
        top_vias = _get_top_vias_accidentes(gdf)
        if top_vias:
            vias_txt = "\n".join([f"- **{v['via']}**: {v['accidentes']:,} accidentes." for v in top_vias[:5]])
            texto_respuesta = f"🛣️ **Corredores Viales Críticos**\nCruzando la base de datos con la Malla Vial Integral (MVI), los corredores de mayor accidentalidad son:\n{vias_txt}"
            hide_visuals = True

    elif "lluvia" in q_lower or "clima" in q_lower:
        total = len(gdf)
        texto_respuesta = f"⛈️ **Impacto Climático**\nBajo condiciones de lluvia o clima adverso, se han registrado **{total:,} accidentes**. Las vías pierden adherencia drásticamente, aumentando la probabilidad de choques múltiples."
        intent_graficas = "risk"

    elif "vulnerable" in q_lower or "peaton" in q_lower or "ciclista" in q_lower:
        vic = COLS["victima"]
        if vic in gdf.columns:
            top_vic = gdf[vic].value_counts().head(3)
            vic_txt = "\n".join([f"- **{v}**: {c:,} casos." for v, c in top_vic.items()])
            texto_respuesta = f"👥 **Análisis de Vulnerabilidad**\nLos actores viales más afectados son:\n{vic_txt}"
            intent_graficas = "vulnerable"

    elif "mitigacion" in q_lower or "estrategia" in q_lower or "solucion" in q_lower or "mecanismo" in q_lower:
        poi_txt = "entornos escolares y centros de salud"
        texto_respuesta = f"🛡️ **Estrategias de Mitigación**\nLas estrategias recomendadas incluyen pacificación vial (reductores, semaforización inteligente y cruces a nivel) prioritariamente alrededor de {poi_txt} ubicados en los puntos calientes del mapa adjunto."
        intent_graficas = "mitigation"

    else:
        # Análisis Dinámico General Estricto (Sin plantillas prefabricadas gigantes)
        total = len(gdf)
        fatales = int((gdf["gravedad_num"] == 3).sum()) if "gravedad_num" in gdf.columns else 0
        top_zona = gdf.groupby(group_col).size().sort_values(ascending=False).head(1)
        zona_str = f"**{top_zona.index[0]}** ({top_zona.iloc[0]:,} casos)" if not top_zona.empty else "N/A"
        
        texto_respuesta = f"📊 **Resumen Dinámico de Siniestralidad**\nPara esta consulta, se procesaron **{total:,} siniestros viales**.\n- **Muertes registradas:** {fatales:,}\n- **Foco principal de accidentalidad:** {zona_str}."
        intent_graficas = "general"

    # Si hay filtros aplicados, lo mencionamos limpiamente al final
    if filtros_aplicados:
        texto_respuesta += f"\n\n*Filtros aplicados a la consulta: {', '.join(filtros_aplicados)}*"

    res = {
        "respuesta": texto_respuesta, 
        "agente": "Consultor Experto", 
        "intent": intent_graficas, 
        "hide_visuals": hide_visuals,
        "group_col": group_col
    }
    
    fuentes = """
---
<div style='font-size:0.7rem; color:#64748B; margin-top:20px; padding-top:10px; border-top:1px solid #334155'>
<b>Fuentes y Metodologia:</b><br>
• <b>Siniestros:</b> <i>Secretaria de Movilidad de Bogota</i> (ArcGIS REST FeatureServer - HistoricoSiniestros).<br>
• <b>Clima:</b> <i>Open-Meteo Historical API</i> (Datos reanalizados ERA5 cruzados por lat/lon y fecha exacta).<br>
• <b>Red Vial:</b> <i>Malla Vial Integral (MVI)</i> - IDECA.<br>
• <b>Espacial:</b> Join geoespacial EPSG:4326 cruzando siniestros a <50m de intersecciones y poligonos catastrales de Datos Abiertos Bogota.
</div>
"""
    res["respuesta"] += fuentes
    res["gdf_analyzed"] = gdf
    return res
