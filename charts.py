"""
Modulo de graficas estadisticas con Plotly — cada pregunta tiene graficas unicas.
"""
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import geopandas as gpd
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import COLS

DARK_BG    = "#0d1b2a"
BLUE       = "#3B82F6"
RED        = "#F87171"
ORANGE     = "#FB923C"
YELLOW     = "#FCD34D"
GREEN      = "#4ADE80"
PURPLE     = "#C084FC"
CYAN       = "#22D3EE"

# Layout base SIN legend (evita duplicacion)
BASE_LAYOUT = dict(
    paper_bgcolor=DARK_BG, plot_bgcolor=DARK_BG,
    font=dict(color="#CBD5E1", family="Inter, sans-serif", size=12),
    margin=dict(l=10, r=10, t=40, b=10),
)


def _apply_layout(fig, height=300, **extra):
    """Aplica layout oscuro sin conflicto de legend."""
    fig.update_layout(**BASE_LAYOUT, height=height, **extra)
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# GRAFICAS PARA ZONAS DE RIESGO
# ═══════════════════════════════════════════════════════════════════════════════

def fig_top_zonas(gdf, group_col=None):
    """Top 10 localidades/zonas por accidentes."""
    loc = group_col if group_col else COLS["localidad"]
    if loc not in gdf.columns:
        return None
    data = gdf.groupby(loc).size().sort_values(ascending=True).tail(10).reset_index(name="n")
    fig = px.bar(data, x="n", y=loc, orientation="h",
                 color="n", color_continuous_scale=["#1E40AF", BLUE, RED],
                 title="Top 10 Zonas por Accidentes")
    _apply_layout(fig, 320, coloraxis_showscale=False)
    fig.update_traces(marker_line_width=0)
    return fig


def fig_horas_pico(gdf):
    """Distribucion horaria con colores por peligrosidad."""
    hora_col = COLS["hora"] if COLS["hora"] in gdf.columns else "hora" if "hora" in gdf.columns else None
    if not hora_col:
        return None
    try:
        g = gdf.copy()
        h = g[hora_col].astype(str).str.extract(r"(\d{1,2})")[0]
        g["h"] = pd.to_numeric(h, errors="coerce")
        g = g.dropna(subset=["h"])
        g["h"] = g["h"].astype(int)
        horas = g.groupby("h").size().reset_index(name="n")
        if horas.empty:
            return None
        q80 = horas["n"].quantile(0.8)
        q50 = horas["n"].quantile(0.5)
        horas["color"] = horas["n"].apply(lambda x: RED if x >= q80 else ORANGE if x >= q50 else BLUE)
        fig = go.Figure(go.Bar(x=horas["h"], y=horas["n"],
                               marker_color=horas["color"],
                               text=horas["n"], textposition="outside"))
        _apply_layout(fig, 280, title="Distribucion Horaria de Accidentes",
                      xaxis_title="Hora", yaxis_title="Accidentes",
                      xaxis=dict(dtick=2, gridcolor="rgba(255,255,255,0.05)"),
                      yaxis=dict(gridcolor="rgba(255,255,255,0.05)"))
        return fig
    except Exception:
        return None

def fig_tendencia(gdf):
    """Tendencia anual con area."""
    if "anio" not in gdf.columns:
        return None
    trend = gdf.groupby("anio").size().reset_index(name="n")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=trend["anio"], y=trend["n"], mode="lines+markers",
                             line=dict(color=BLUE, width=2.5), marker=dict(size=8),
                             fill="tozeroy", fillcolor="rgba(59,130,246,0.15)"))
    _apply_layout(fig, 260, title="Tendencia Anual",
                  xaxis=dict(dtick=1, gridcolor="rgba(255,255,255,0.05)"),
                  yaxis=dict(gridcolor="rgba(255,255,255,0.05)"))
    return fig


def fig_clima_lluvia(gdf):
    """Accidentes por nivel de lluvia."""
    try:
        from tools.weather_historical import get_cached_weather
        _, stats = get_cached_weather(gdf)
        if not stats or "accidentes_por_lluvia" not in stats:
            return None
        data = pd.DataFrame([{"Lluvia": k, "n": v}
                             for k, v in stats["accidentes_por_lluvia"].items()])
        data = data.sort_values("n", ascending=False)
        cmap = {"Seco": YELLOW, "Leve": BLUE, "Moderada": ORANGE, "Fuerte": RED}
        colors = [cmap.get(c, BLUE) for c in data["Lluvia"]]
        fig = go.Figure(go.Bar(x=data["Lluvia"], y=data["n"],
                               marker_color=colors,
                               text=data["n"], textposition="outside"))
        _apply_layout(fig, 280, title="Accidentes segun Nivel de Lluvia",
                      yaxis=dict(gridcolor="rgba(255,255,255,0.05)"))
        return fig
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# GRAFICAS PARA POBLACION VULNERABLE
# ═══════════════════════════════════════════════════════════════════════════════

def fig_victimas_tipo(gdf):
    """Barras + linea de gravedad por tipo de victima."""
    vic = COLS["victima"]
    if vic not in gdf.columns or "gravedad_num" not in gdf.columns:
        return None
    data = gdf.groupby(vic).agg(total=("gravedad_num", "count"),
                                 grav=("gravedad_num", "mean")).reset_index()
    data = data.sort_values("total", ascending=False)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(name="Casos", x=data[vic], y=data["total"],
                         marker_color=BLUE, opacity=0.85), secondary_y=False)
    fig.add_trace(go.Scatter(name="Gravedad", x=data[vic], y=data["grav"],
                             mode="markers+lines", marker=dict(color=RED, size=10),
                             line=dict(color=RED, width=2)), secondary_y=True)
    _apply_layout(fig, 300, title="Victimas por Tipo y Gravedad")
    fig.update_yaxes(title_text="Total", secondary_y=False, gridcolor="rgba(255,255,255,0.05)")
    fig.update_yaxes(title_text="Gravedad", secondary_y=True, range=[1, 3])
    return fig


def fig_victimas_zona(gdf, group_col=None):
    """Barras agrupadas: tipo de victima por zona critica."""
    loc = group_col if group_col else COLS["localidad"]
    vic = COLS["victima"]
    if loc not in gdf.columns or vic not in gdf.columns:
        return None
    top_z = gdf.groupby(loc).size().sort_values(ascending=False).head(5).index
    filt = gdf[gdf[loc].isin(top_z)]
    pivot = filt.groupby([loc, vic]).size().reset_index(name="n")
    fig = px.bar(pivot, x=loc, y="n", color=vic, barmode="group",
                 title="Victimas por Tipo en Zonas Criticas",
                 color_discrete_sequence=[BLUE, ORANGE, RED, PURPLE, GREEN])
    _apply_layout(fig, 320, legend=dict(orientation="h", y=-0.2,
                                         bgcolor="rgba(0,0,0,0)", font_color="#94A3B8"))
    return fig


def fig_gravedad_donut(gdf):
    """Donut de distribucion por gravedad."""
    grav = COLS["gravedad"]
    if grav not in gdf.columns:
        return None
    counts = gdf[grav].value_counts().reset_index()
    counts.columns = ["gravedad", "n"]
    fig = px.pie(counts, values="n", names="gravedad", hole=0.55,
                 title="Distribucion de Gravedad",
                 color_discrete_map={"Muerto": RED, "Herido": ORANGE, "Solo Danos": YELLOW})
    _apply_layout(fig, 300, legend=dict(orientation="h", y=-0.1,
                                         bgcolor="rgba(0,0,0,0)", font_color="#94A3B8"))
    fig.update_traces(textfont_color="#E2E8F0")
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# GRAFICAS PARA MECANISMOS DE REDUCCION
# ═══════════════════════════════════════════════════════════════════════════════

def fig_tipo_accidente(gdf):
    """Barras horizontales: tipo de accidente y gravedad."""
    tipo = COLS["tipo"]
    if tipo not in gdf.columns or "gravedad_num" not in gdf.columns:
        return None
    data = gdf.groupby(tipo).agg(n=("gravedad_num", "count"),
                                  grav=("gravedad_num", "mean")).reset_index()
    data = data.sort_values("n", ascending=True)
    fig = px.bar(data, x="n", y=tipo, orientation="h",
                 color="grav", color_continuous_scale=["#22D3EE", ORANGE, RED],
                 title="Tipo de Accidente vs Gravedad Media",
                 labels={"n": "Casos", "grav": "Gravedad"})
    _apply_layout(fig, 320, coloraxis_colorbar=dict(title="Grav"))
    return fig


def fig_dia_semana(gdf):
    """Barras: accidentes por dia de la semana."""
    fecha_col = COLS["fecha"] if COLS["fecha"] in gdf.columns else "fecha" if "fecha" in gdf.columns else None
    if not fecha_col:
        return None
    try:
        g = gdf.copy()
        g["dow"] = pd.to_datetime(g[fecha_col], errors="coerce").dt.dayofweek
        dias = {0: "Lun", 1: "Mar", 2: "Mie", 3: "Jue", 4: "Vie", 5: "Sab", 6: "Dom"}
        counts = g.groupby("dow").size().reset_index(name="n")
        counts["dia"] = counts["dow"].map(dias)
        colors = [RED if d in [4, 5] else BLUE for d in counts["dow"]]
        fig = go.Figure(go.Bar(x=counts["dia"], y=counts["n"],
                               marker_color=colors,
                               text=counts["n"], textposition="outside"))
        _apply_layout(fig, 260, title="Accidentes por Dia de la Semana")
        fig.update_yaxes(gridcolor="rgba(255,255,255,0.05)")
        return fig
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# GRAFICAS PARA PRIORIZACION POT
# ═══════════════════════════════════════════════════════════════════════════════

def fig_priority_scatter(priority_df, group_col=None):
    """Scatter: frecuencia vs gravedad coloreado por prioridad."""
    if priority_df is None or len(priority_df) == 0:
        return None
    loc = group_col if group_col else COLS["localidad"]
    cmap = {"CRITICA": RED, "CRÍTICA": RED, "ALTA": ORANGE, "MEDIA": YELLOW, "BAJA": GREEN}
    fig = px.scatter(priority_df, x="n_accidentes", y="gravedad_media",
                     size="score_po", color="prioridad_po",
                     hover_name=loc, text=loc, color_discrete_map=cmap,
                     title="Matriz de Priorizacion POT",
                     labels={"n_accidentes": "Accidentes", "gravedad_media": "Gravedad",
                             "prioridad_po": "Prioridad"})
    fig.update_traces(textposition="top center", textfont_size=9, textfont_color="#CBD5E1")
    _apply_layout(fig, 380, legend=dict(bgcolor="rgba(0,0,0,0)", font_color="#94A3B8"))
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.05)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.05)")
    return fig


def fig_fatales_por_zona(gdf, group_col=None):
    """Barras: fatales por localidad/zona."""
    loc = group_col if group_col else COLS["localidad"]
    if loc not in gdf.columns or "gravedad_num" not in gdf.columns:
        return None
    data = gdf[gdf["gravedad_num"] == 3].groupby(loc).size().sort_values(ascending=True).tail(8)
    data = data.reset_index(name="fatales")
    fig = px.bar(data, x="fatales", y=loc, orientation="h",
                 color="fatales", color_continuous_scale=[ORANGE, RED],
                 title="Victimas Fatales por Zona")
    _apply_layout(fig, 300, coloraxis_showscale=False)
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# DISPATCHER
# ═══════════════════════════════════════════════════════════════════════════════

def get_charts_for_intent(intent: str, gdf: gpd.GeoDataFrame,
                           priority_df=None, group_col=None) -> list:
    """Cada pregunta tiene graficas diferentes y especificas."""
    charts = []
    if intent == "risk":
        charts = [fig_top_zonas(gdf, group_col), fig_horas_pico(gdf),
                  fig_tendencia(gdf), fig_clima_lluvia(gdf)]
    elif intent == "vulnerable":
        charts = [fig_victimas_tipo(gdf), fig_victimas_zona(gdf, group_col),
                  fig_clima_lluvia(gdf)]
    elif intent == "mitigation":
        charts = [fig_tipo_accidente(gdf), fig_dia_semana(gdf),
                  fig_gravedad_donut(gdf)]
    elif intent == "priority":
        charts = [fig_priority_scatter(priority_df, group_col), fig_fatales_por_zona(gdf, group_col),
                  fig_tendencia(gdf)]
    else:
        # Fallback para intent "general"
        charts = [fig_tendencia(gdf), fig_gravedad_donut(gdf), fig_top_zonas(gdf, group_col), fig_dia_semana(gdf)]
    return [c for c in charts if c is not None]

# ──────────────────────────────────────────────────────────────────────────────
# EXTENSIONES V3: clima real unido a la base y contexto auxiliar
# ──────────────────────────────────────────────────────────────────────────────

def fig_clima_contexto(gdf):
    """Grafica variables climáticas que ya fueron unidas a los siniestros por fecha."""
    if gdf is None or len(gdf) == 0:
        return None
    climate_cols = [c for c in gdf.columns if str(c).startswith("clima_")]
    if not climate_cols:
        return None
    preferred = [c for c in climate_cols if any(k in str(c).lower() for k in ["precip", "lluv", "rain", "temp", "viento", "wind", "humedad", "humidity"])] or climate_cols[:5]
    rows = []
    for c in preferred[:6]:
        s = pd.to_numeric(gdf[c], errors="coerce")
        if s.notna().sum() >= 3:
            rows.append({"variable": str(c).replace("clima_", ""), "promedio": float(s.mean()), "con_dato": int(s.notna().sum())})
    if not rows:
        return None
    data = pd.DataFrame(rows).sort_values("promedio", ascending=True)
    fig = px.bar(data, x="promedio", y="variable", orientation="h",
                 text="con_dato", title="Contexto climático asociado a los siniestros")
    _apply_layout(fig, 300, xaxis_title="Promedio", yaxis_title="Variable climática")
    fig.update_traces(texttemplate="%{text} datos", textposition="outside")
    return fig


def fig_context_layers(result):
    """Grafica cuántos siniestros quedaron cercanos a capas auxiliares usadas."""
    if not result:
        return None
    ctx = ((result.get("stats") or {}).get("contexto") or {})
    prox = ctx.get("proximity") or {}
    rows = []
    labels = {
        "poi": "POI",
        "camaras_salvavidas": "Cámaras",
        "red_semaforica": "Semáforos",
        "malla_vial": "Vías",
    }
    for k, v in prox.items():
        if isinstance(v, dict) and v.get("used"):
            rows.append({"capa": labels.get(k, k), "siniestros_cercanos": v.get("siniestros_cercanos", 0), "porcentaje": v.get("porcentaje", 0)})
    if not rows:
        return None
    data = pd.DataFrame(rows).sort_values("siniestros_cercanos", ascending=True)
    fig = px.bar(data, x="siniestros_cercanos", y="capa", orientation="h",
                 text="porcentaje", title="Siniestros relacionados con capas auxiliares")
    _apply_layout(fig, 280, xaxis_title="Siniestros cercanos", yaxis_title="Capa")
    fig.update_traces(texttemplate="%{text}%", textposition="outside")
    return fig


# Sobrescribe el dispatcher anterior con soporte opcional para result.
def get_charts_for_intent(intent: str, gdf: gpd.GeoDataFrame,
                           priority_df=None, group_col=None, result: dict = None) -> list:
    """Cada pregunta genera gráficas alineadas con los datos usados."""
    charts = []
    if intent == "risk":
        charts = [fig_top_zonas(gdf, group_col), fig_horas_pico(gdf), fig_tendencia(gdf), fig_clima_contexto(gdf)]
    elif intent == "vulnerable":
        charts = [fig_victimas_tipo(gdf), fig_victimas_zona(gdf, group_col), fig_clima_contexto(gdf)]
    elif intent == "mitigation":
        charts = [fig_tipo_accidente(gdf), fig_dia_semana(gdf), fig_context_layers(result), fig_clima_contexto(gdf)]
    elif intent == "priority":
        charts = [fig_priority_scatter(priority_df, group_col), fig_fatales_por_zona(gdf, group_col), fig_context_layers(result), fig_tendencia(gdf)]
    elif intent == "climate":
        charts = [fig_clima_contexto(gdf), fig_horas_pico(gdf), fig_top_zonas(gdf, group_col)]
    else:
        charts = [fig_tendencia(gdf), fig_gravedad_donut(gdf), fig_top_zonas(gdf, group_col), fig_clima_contexto(gdf)]
    return [c for c in charts if c is not None]
