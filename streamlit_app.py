# -*- coding: utf-8 -*-
"""
SiniestralIA Bogotá — interfaz Streamlit.
Flujo: pregunta -> carga centralizada -> orquestador -> evidencia -> respuesta -> tablas/gráficas/mapa.
"""
import os
import sys
import time
import pandas as pd
import geopandas as gpd
import streamlit as st
import streamlit.components.v1 as components

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from tools.data_loader import (
    load_siniestros,
    load_sector_catastral,
    load_camaras,
    load_semaforos,
    load_demografia,
    load_pois,
    load_malla_vial,
    load_upz,
    load_clima_historico,
    get_data_inventory,
)
from tools.weather_tool import get_current_weather
from agents.orchestrator import Orchestrator
from tools.map_tool import build_map_for_intent, get_map_html
from tools.charts import get_charts_for_intent

st.set_page_config(page_title="SiniestralIA Bogotá", page_icon="🚦", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
* { font-family: 'Inter', sans-serif; }
.stApp { background: linear-gradient(135deg, #0a0e1a 0%, #0d1b2a 50%, #111827 100%); }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0f1724 0%, #131f30 100%) !important; border-right: 1px solid rgba(99,179,237,0.12); }
h1,h2,h3,h4,p,li,td,div { color: #CBD5E1; }
.agent-badge { display:inline-flex; align-items:center; gap:6px; padding:4px 14px; border-radius:20px; font-size:.78rem; font-weight:600; margin-bottom:6px; }
.badge-risk { background:rgba(239,68,68,.12); color:#F87171; border:1px solid rgba(239,68,68,.25); }
.badge-population { background:rgba(168,85,247,.12); color:#C084FC; border:1px solid rgba(168,85,247,.25); }
.badge-mitigation { background:rgba(34,197,94,.12); color:#4ADE80; border:1px solid rgba(34,197,94,.25); }
.badge-priority { background:rgba(245,158,11,.12); color:#FCD34D; border:1px solid rgba(245,158,11,.25); }
.data-pill { display:inline-flex; gap:5px; background:rgba(59,130,246,.08); border:1px solid rgba(59,130,246,.15); border-radius:8px; padding:5px 10px; margin:2px 3px; font-size:.72rem; color:#94A3B8; }
.data-pill .val { color:#60A5FA; font-weight:600; }
.stButton > button { background: linear-gradient(135deg, #1E40AF, #3B82F6) !important; color:white !important; border:none !important; border-radius:10px !important; font-weight:500 !important; }
.evidence-card { background:rgba(15,23,42,.72); border:1px solid rgba(96,165,250,.16); border-radius:16px; padding:12px 14px; margin:8px 0 14px; box-shadow:0 10px 24px rgba(0,0,0,.18); }
.small-note { color:#94A3B8; font-size:.78rem; }
.weather-card {
  background:linear-gradient(135deg, rgba(30,64,175,.28), rgba(15,23,42,.92));
  border:1px solid rgba(96,165,250,.24);
  border-radius:16px;
  padding:13px 14px;
  margin:10px 0 14px;
  box-shadow:0 10px 25px rgba(0,0,0,.22);
}
.weather-title { color:#E0F2FE; font-size:.75rem; font-weight:800; letter-spacing:.04em; text-transform:uppercase; margin-bottom:8px; }
.weather-main { display:flex; align-items:center; justify-content:space-between; gap:10px; }
.weather-temp { color:#FFFFFF; font-size:1.45rem; font-weight:800; line-height:1; }
.weather-cond { color:#BFDBFE; font-size:.82rem; margin-top:4px; }
.weather-risk { display:inline-flex; align-items:center; justify-content:center; padding:6px 9px; border-radius:999px; font-size:.68rem; font-weight:800; border:1px solid rgba(255,255,255,.18); }
.risk-bajo { background:rgba(34,197,94,.16); color:#86EFAC; }
.risk-medio { background:rgba(245,158,11,.18); color:#FCD34D; }
.risk-alto { background:rgba(239,68,68,.18); color:#FCA5A5; }
.risk-neutro { background:rgba(148,163,184,.15); color:#CBD5E1; }
div[data-testid="stDataFrame"] { border:1px solid rgba(96,165,250,.16); border-radius:14px; overflow:hidden; box-shadow:0 10px 22px rgba(0,0,0,.16); }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Cargando base maestra y capas espaciales...")
def load_all_data():
    inventory = get_data_inventory()
    siniestros = load_siniestros()
    sectores = load_sector_catastral()
    # V4: UPZ se deja fuera del flujo operativo para mejorar rendimiento y consistencia.
    # El análisis territorial usa Sector Catastral o Localidad.
    upz = None
    pois = load_pois()
    vias = load_malla_vial()
    camaras = load_camaras()
    semaforos = load_semaforos()
    demografia = load_demografia()
    clima = load_clima_historico()
    return siniestros, sectores, upz, pois, vias, camaras, semaforos, demografia, clima, inventory


try:
    (
        siniestros_gdf,
        sectores_gdf,
        upz_gdf,
        pois_gdf,
        vias_gdf,
        camaras_gdf,
        semaforos_gdf,
        demografia_df,
        clima_df,
        data_inventory,
    ) = load_all_data()
except Exception as exc:
    st.error(f"Error cargando datos: {exc}")
    st.stop()

BADGES = {
    "RiskAgent": ("badge-risk", "Zonas de riesgo"),
    "PopulationAgent": ("badge-population", "Población vulnerable"),
    "MitigationAgent": ("badge-mitigation", "Mecanismos de reducción"),
    "PriorityAgent": ("badge-priority", "Priorización PO/POT"),
}


def render_badge(agent_name: str, elapsed: float | None = None):
    css, label = BADGES.get(agent_name, ("badge-risk", agent_name or "Agente"))
    t = f"<span style='color:#4ADE80;font-size:.72rem;margin-left:6px'>({elapsed:.1f}s)</span>" if elapsed is not None else ""
    st.markdown(f"<span class='agent-badge {css}'>{label}</span>{t}", unsafe_allow_html=True)


COLUMN_LABELS = {
    "zona_sector": "Sector catastral",
    "LOCALIDAD": "Localidad",
    "localidad": "Localidad",
    "accidentes": "Siniestros",
    "n_accidentes": "Siniestros",
    "participacion_%": "% del total",
    "gravedad_media": "Gravedad media",
    "fatales": "Fatales",
    "heridos": "Heridos",
    "score_riesgo": "Score de riesgo",
    "score_po": "Score PO/POT",
    "prioridad_po": "Prioridad",
    "instrumento_po": "Instrumento recomendado",
    "n_vulnerables": "Actores vulnerables",
    "casos": "Casos",
    "casos_vulnerables": "Casos vulnerables",
    "score_vulnerabilidad": "Score vulnerabilidad",
    "vulnerabilidad_base": "Exposición base",
    "problema": "Problema detectado",
    "medida": "Medida recomendada",
    "donde": "Dónde aplicarla",
    "variable_climatica": "Variable climática",
    "promedio": "Promedio",
    "min": "Mínimo",
    "max": "Máximo",
    "con_dato": "Registros con dato",
    "valores_frecuentes": "Valores frecuentes",
}


def prettify_table(rows, group_col=None) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    labels = dict(COLUMN_LABELS)
    if group_col and group_col in df.columns and group_col not in labels:
        labels[group_col] = "Sector catastral" if "sector" in str(group_col).lower() else "Zona"

    df = df.rename(columns={c: labels.get(c, str(c).replace("_", " ").title()) for c in df.columns})

    # Redondeo visual, sin alterar la evidencia original.
    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].round(3)
    return df


def render_tables_and_charts(result: dict, analysed_data: gpd.GeoDataFrame):
    tables = result.get("tables") or {}
    if tables:
        st.markdown("### 📋 Evidencia tabular usada por el agente")
        group_col = result.get("group_col")
        for title, rows in tables.items():
            if rows:
                clean_df = prettify_table(rows, group_col=group_col)
                with st.expander(title, expanded=True):
                    st.markdown("<div class='small-note'>Tabla generada únicamente con los registros usados para responder la pregunta.</div>", unsafe_allow_html=True)
                    st.dataframe(
                        clean_df,
                        use_container_width=True,
                        hide_index=True,
                        height=min(420, 72 + 36 * max(len(clean_df), 3)),
                    )

    try:
        charts = get_charts_for_intent(
            result.get("intent", "general"),
            analysed_data,
            priority_df=result.get("priority_df"),
            group_col=result.get("group_col"),
            result=result,
        )
        if charts:
            st.markdown("### 📊 Gráficas que respaldan la respuesta")
            cols = st.columns(2)
            for idx, fig in enumerate(charts):
                cols[idx % 2].plotly_chart(fig, use_container_width=True)
    except Exception as exc:
        st.warning(f"No se pudieron generar algunas gráficas: {exc}")


with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:8px 0 16px'>
        <div style='font-size:2.2rem'>🚦</div>
        <div style='font-size:1.15rem;font-weight:700;color:#60A5FA'>SiniestralIA</div>
        <div style='font-size:.7rem;color:#64748B;margin-top:2px'>Sistema multi-agente · Bogotá D.C.</div>
    </div>
    """, unsafe_allow_html=True)

    try:
        w = get_current_weather()
        condicion = w.get("condicion", "Sin dato")
        temp = w.get("temperatura_c", "-")
        riesgo = str(w.get("riesgo_clima", "Sin dato")).upper()
        risk_class = "risk-neutro"
        if "BAJO" in riesgo:
            risk_class = "risk-bajo"
        elif "MEDIO" in riesgo:
            risk_class = "risk-medio"
        elif "ALTO" in riesgo:
            risk_class = "risk-alto"
        st.markdown(f"""
        <div class='weather-card'>
          <div class='weather-title'>🌦️ Contexto climático actual</div>
          <div class='weather-main'>
            <div>
              <div class='weather-temp'>{temp} °C</div>
              <div class='weather-cond'>{condicion}</div>
            </div>
            <div class='weather-risk {risk_class}'>Riesgo {riesgo}</div>
          </div>
        </div>
        """, unsafe_allow_html=True)
    except Exception:
        pass

    pills = ""
    if siniestros_gdf is not None:
        if "anio" in siniestros_gdf.columns and not siniestros_gdf.empty:
            yrs = sorted(siniestros_gdf["anio"].dropna().astype(int).unique())
            period = f" ({yrs[0]}-{yrs[-1]})" if yrs else ""
        else:
            period = ""
        demo = " · demo" if "_datos_sinteticos" in siniestros_gdf.columns else ""
        pills += f"<span class='data-pill'>Siniestros <span class='val'>{len(siniestros_gdf):,}</span>{period}{demo}</span>"
    for label, layer in [("Sectores", sectores_gdf), ("POI", pois_gdf), ("Vías", vias_gdf), ("Cámaras", camaras_gdf), ("Semáforos", semaforos_gdf)]:
        if layer is not None:
            try:
                pills += f"<span class='data-pill'>{label} <span class='val'>{len(layer):,}</span></span>"
            except Exception:
                pills += f"<span class='data-pill'>{label} <span class='val'>OK</span></span>"
    if clima_df is not None:
        pills += f"<span class='data-pill'>Clima <span class='val'>{len(clima_df):,}</span></span>"

    st.markdown("<div style='font-size:.78rem;color:#64748B;font-weight:600;margin-bottom:6px'>Capas activas</div>", unsafe_allow_html=True)
    st.markdown(f"<div style='display:flex;flex-wrap:wrap'>{pills}</div>", unsafe_allow_html=True)

    with st.expander("Ver diagnóstico de archivos detectados", expanded=False):
        st.dataframe(pd.DataFrame(data_inventory), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("**Rendimiento**")
    usar_llm = st.toggle(
        "Redacción con Ollama",
        value=False,
        help="Déjalo apagado para exposiciones o pruebas rápidas. El análisis sigue usando agentes y evidencia; sólo cambia la redacción final."
    )
    os.environ["USE_LLM_SYNTHESIS"] = "1" if usar_llm else "0"

    mapa_detallado = st.toggle(
        "Mapa detallado",
        value=False,
        help="Apagado genera un mapa rápido con sectores y puntos representativos. Encendido dibuja más elementos y puede tardar más."
    )
    st.session_state["mapa_detallado"] = bool(mapa_detallado)

    st.markdown("---")
    st.markdown("**Preguntas base**")
    quick_questions = [
        "¿Qué zona tiene mayor probabilidad de ocurrencia de un accidente?",
        "¿Qué población es más vulnerable en Bogotá?",
        "¿Qué mecanismos pueden implementarse para reducir los accidentes?",
        "¿Cómo priorizar en el PO/POT la gestión del riesgo de accidentes?",
    ]
    for i, q in enumerate(quick_questions):
        if st.button(q, key=f"quick_{i}", use_container_width=True):
            st.session_state.pending_query = q
            st.session_state.messages.append({"role": "user", "content": q})
            st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_query" not in st.session_state:
    st.session_state.pending_query = None

st.title("SiniestralIA Bogotá")
st.caption("Haz una pregunta; el sistema filtra datos reales, calcula indicadores y genera mapa/gráficas coherentes con la respuesta.")

if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.markdown("""
Hola, soy **SiniestralIA**. Puedo responder las cuatro preguntas base del proyecto y también consultas con filtros, por ejemplo: *peatones en 2022*, *zonas con siniestros fatales*, *mecanismos para motociclistas* o *priorización por localidad*.
""")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            render_badge(msg.get("agente", "RiskAgent"))
        st.markdown(msg["content"], unsafe_allow_html=True)


def process_query(query: str):
    with st.chat_message("assistant"):
        t0 = time.time()
        orchestrator = Orchestrator(
            siniestros_gdf=siniestros_gdf,
            upz_gdf=None,
            pois_gdf=pois_gdf,
            sectors_gdf=sectores_gdf,
            camaras_gdf=camaras_gdf,
            semaforos_gdf=semaforos_gdf,
            demografia_df=demografia_df,
            clima_df=clima_df,
            vias_gdf=vias_gdf,
        )
        result = orchestrator.run(query)
        elapsed = time.time() - t0
        agent = result.get("agente", result.get("agente_usado", "RiskAgent"))
        render_badge(agent, elapsed)
        st.markdown(result.get("respuesta", "No se pudo generar respuesta."), unsafe_allow_html=True)

        analysed_data = result.get("gdf_analyzed", siniestros_gdf)

        plan = result.get("analysis_plan") or {}
        if plan:
            with st.expander("🧠 Plan de análisis ejecutado", expanded=False):
                st.markdown(f"**Intención detectada:** `{plan.get('intent')}`")
                unidad = plan.get('spatial_unit')
                if unidad == "upz":
                    unidad = "sector"
                capas = [c for c in (plan.get('required_layers', []) or []) if c != "upz"]
                st.markdown(f"**Unidad espacial:** `{unidad}`")
                st.markdown(f"**Capas usadas por el agente:** {', '.join(capas)}")
                st.markdown(f"**Mapa seleccionado:** `{plan.get('map_kind')}`")
                st.caption(plan.get("reasoning", ""))

        render_tables_and_charts(result, analysed_data)

        if not result.get("hide_visuals", False):
            try:
                with st.spinner("Construyendo mapa según la pregunta..."):
                    spatial_unit = result.get("spatial_unit") or (result.get("analysis_plan") or {}).get("spatial_unit") or "sector"
                    if spatial_unit == "upz":
                        spatial_unit = "sector"
                    poly_layer = sectores_gdf if spatial_unit == "sector" else None
                    fast_map = not bool(st.session_state.get("mapa_detallado", False))

                    map_obj = build_map_for_intent(
                        result.get("intent", "risk"),
                        analysed_data,
                        gdf_poly=poly_layer,
                        pois_gdf=pois_gdf,
                        camaras_gdf=camaras_gdf,
                        semaforos_gdf=semaforos_gdf,
                        demografia_df=demografia_df,
                        vias_gdf=vias_gdf,
                        title=result.get("map_title", "Mapa de siniestralidad"),
                        stats=result.get("stats"),
                        priority_df=result.get("priority_df"),
                        group_col=result.get("group_col"),
                        spatial_unit=spatial_unit,
                        map_kind=result.get("map_kind"),
                        fast_mode=fast_map,
                    )
                    modo = "rápido" if fast_map else "detallado"
                    st.markdown(f"### 🗺️ Mapa interactivo asociado a la respuesta · modo {modo}")
                    components.html(get_map_html(map_obj), height=760, scrolling=True)
            except Exception as exc:
                st.error(f"Error renderizando el mapa: {exc}")

        st.session_state.messages.append({"role": "assistant", "content": result.get("respuesta", ""), "agente": agent})


if st.session_state.pending_query:
    q = st.session_state.pending_query
    st.session_state.pending_query = None
    process_query(q)

if prompt := st.chat_input("Pregunta sobre siniestralidad vial en Bogotá..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)
    process_query(prompt)
