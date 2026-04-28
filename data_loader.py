# -*- coding: utf-8 -*-
"""
Carga centralizada de datos para SiniestralIA.

Objetivo:
- Usar primero el CSV maestro SINIESTROS_FINAL_MAESTRO_CATEGORIAS.
- Asociarlo con la geometría de siniestros mediante CODIGO_ACCIDENTE (CSV) ↔ CODIGO_ACC (shape/geojson).
- Cargar capas auxiliares sólo como soporte: clima, POI, cámaras, semáforos, malla vial, UPZ y sector catastral.
- Evitar que la app caiga silenciosamente a datos sintéticos sin avisar.
"""
from __future__ import annotations

import os
import re
import sys
import unicodedata
from pathlib import Path
from typing import Iterable, Optional, Any

import pandas as pd
import geopandas as gpd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import DATA_DIR, RAW_DIR, PROCESSED_DIR, COLS

try:
    from config import SINIESTROS_FILE, MALLA_VIAL_FILE, UPZ_SHAPE_FILE, CAMARAS_FILE, SEMAFOROS_FILE
except Exception:  # compatibilidad si config.py todavía no tiene alguna constante
    SINIESTROS_FILE = os.path.join(PROCESSED_DIR, "siniestros_completos.csv")
    MALLA_VIAL_FILE = os.path.join(RAW_DIR, "malla_vial_bogota.geojson")
    UPZ_SHAPE_FILE = os.path.join(RAW_DIR, "upz_bogota.geojson")
    CAMARAS_FILE = os.path.join(RAW_DIR, "camaras_salvavidas", "Camaras_Salvavidas_Bogota.shp")
    SEMAFOROS_FILE = os.path.join(RAW_DIR, "red_semaforica", "Red_Semafórica_de_Bogotá_D.C..shp")

DATA_DIR_P = Path(DATA_DIR)
RAW_DIR_P = Path(RAW_DIR)
PROCESSED_DIR_P = Path(PROCESSED_DIR)

VECTOR_EXTS = {".shp", ".geojson", ".json", ".gpkg"}
CSV_EXTS = {".csv"}
SKIP_PARTS = {"venv", "__pycache__", ".git", "maps", "output"}


# ──────────────────────────────────────────────────────────────────────────────
# Normalización y descubrimiento de archivos
# ──────────────────────────────────────────────────────────────────────────────

def _strip_accents(text: Any) -> str:
    text = str(text or "")
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def _norm_text(text: Any) -> str:
    text = _strip_accents(text).lower().strip()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text


def _iter_data_files(exts: Iterable[str]) -> list[Path]:
    out: list[Path] = []
    if not DATA_DIR_P.exists():
        return out
    for p in DATA_DIR_P.rglob("*"):
        if not p.is_file():
            continue
        if any(part in SKIP_PARTS for part in p.parts):
            continue
        if p.suffix.lower() in exts:
            out.append(p)
    return out


def _score_path(path: Path, tokens: list[str], preferred_names: list[str] | None = None) -> int:
    name = _norm_text(path.stem)
    full = _norm_text(str(path))
    score = 0
    preferred_names = preferred_names or []
    for pref in preferred_names:
        pref_norm = _norm_text(pref)
        if name == pref_norm:
            score += 1000
        elif pref_norm in name:
            score += 500
    for token in tokens:
        token_norm = _norm_text(token)
        if token_norm in name:
            score += 100
        elif token_norm in full:
            score += 30
    if "processed" in full:
        score += 20
    if "raw" in full:
        score += 10
    return score


def _discover_file(tokens: list[str], exts: Iterable[str], preferred_names: list[str] | None = None,
                   explicit: str | None = None) -> Optional[str]:
    if explicit and os.path.exists(explicit):
        return explicit

    candidates = _iter_data_files(exts)
    if not candidates:
        return None

    ranked = []
    for p in candidates:
        score = _score_path(p, tokens, preferred_names)
        # exige al menos un token en el nombre/ruta para evitar leer cualquier archivo por accidente
        if score > 0:
            ranked.append((score, p))
    if not ranked:
        return None
    ranked.sort(key=lambda x: x[0], reverse=True)
    return str(ranked[0][1])


def _normalize_columns(df: pd.DataFrame | gpd.GeoDataFrame) -> pd.DataFrame | gpd.GeoDataFrame:
    rename = {}
    for c in df.columns:
        if c == "geometry":
            continue
        rename[c] = _norm_text(c)
    return df.rename(columns=rename)


def _read_csv_auto(path: str) -> pd.DataFrame:
    last_error = None
    for enc in ["utf-8-sig", "utf-8", "latin-1", "cp1252"]:
        for sep in [None, ",", ";", "\t", "|"]:
            try:
                kwargs = {"encoding": enc, "low_memory": False}
                if sep is None:
                    kwargs.update({"sep": None, "engine": "python"})
                else:
                    kwargs.update({"sep": sep})
                df = pd.read_csv(path, **kwargs)
                if df.shape[1] > 1 and not df.empty:
                    return df
            except Exception as exc:
                last_error = exc
    raise RuntimeError(f"No pude leer el CSV {path}. Último error: {last_error}")


def _read_vector_auto(path: str) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(path)
    gdf = _normalize_columns(gdf)
    if gdf.crs is None:
        # La mayoría de GeoJSON vienen en WGS84. Si un shape local está en otro CRS,
        # lo ideal es definirlo antes en QGIS; aquí dejamos EPSG:4326 como fallback seguro.
        gdf = gdf.set_crs(epsg=4326, allow_override=True)
    elif gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)
    return gdf


def _first_existing_col(df: pd.DataFrame, candidates: list[str]) -> Optional[str]:
    lookup = {_norm_text(c): c for c in df.columns}
    for c in candidates:
        cn = _norm_text(c)
        if cn in lookup:
            return lookup[cn]
    return None


def _norm_join_value(value: Any) -> str:
    if pd.isna(value):
        return ""
    txt = str(value).strip()
    # 123.0 -> 123
    if re.fullmatch(r"\d+\.0", txt):
        txt = txt[:-2]
    return txt.upper().replace(" ", "")


def _coalesce_columns(df: pd.DataFrame, target: str, candidates: list[str]) -> pd.DataFrame:
    """Crea/llena una columna canónica a partir de nombres posibles."""
    existing = _first_existing_col(df, candidates)
    if existing is None:
        return df
    if target in df.columns and target != existing:
        df[target] = df[target].where(df[target].notna(), df[existing])
        if existing != target:
            df = df.drop(columns=[existing])
    elif existing != target:
        df = df.rename(columns={existing: target})
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Catálogo de capas
# ──────────────────────────────────────────────────────────────────────────────

def find_master_siniestros_csv() -> Optional[str]:
    return _discover_file(
        tokens=["siniestro", "final", "maestro", "categoria"],
        exts=CSV_EXTS,
        preferred_names=[
            "SINIESTROS_FINAL_MAESTRO_CATEGORIAS",
            "siniestros_final_maestro_categorias",
            "siniestros_completos",
        ],
        explicit=SINIESTROS_FILE if os.path.basename(SINIESTROS_FILE).lower() != "siniestros_completos.csv" else None,
    ) or (_discover_file(
        tokens=["siniestro", "completo"],
        exts=CSV_EXTS,
        preferred_names=["siniestros_completos"],
        explicit=SINIESTROS_FILE,
    ))


def find_siniestros_geometry_file() -> Optional[str]:
    return _discover_file(
        tokens=["siniestro"],
        exts=VECTOR_EXTS,
        preferred_names=[
            "siniestros_viales",
            "historico_siniestros",
            "siniestros",
            "accidentes",
        ],
    )


def find_clima_file() -> Optional[str]:
    return _discover_file(
        tokens=["clima"],
        exts=CSV_EXTS,
        preferred_names=["clima_historico", "datos_climaticos"],
        explicit=os.path.join(PROCESSED_DIR, "clima_historico.csv"),
    )


def find_poi_file() -> Optional[str]:
    return _discover_file(
        tokens=["poi"],
        exts=VECTOR_EXTS,
        preferred_names=["poi_bogota", "puntos_interes_bogota", "puntos_de_interes_bogota"],
        explicit=os.path.join(PROCESSED_DIR, "poi_bogota.geojson"),
    )


def get_data_inventory() -> list[dict]:
    """Devuelve qué archivos está detectando realmente el proyecto."""
    items = [
        ("CSV maestro de siniestros", find_master_siniestros_csv()),
        ("Geometría de siniestros / histórico", find_siniestros_geometry_file()),
        ("Datos climáticos históricos", find_clima_file()),
        ("Puntos de interés Bogotá", find_poi_file()),
        ("Cámaras salvavidas", _discover_file(["camara", "salvavida"], VECTOR_EXTS, ["camaras_salvavidas"], CAMARAS_FILE)),
        ("Red semafórica", _discover_file(["semafor"], VECTOR_EXTS, ["red_semaforica"], SEMAFOROS_FILE)),
        ("Malla vial Bogotá", _discover_file(["malla", "vial"], VECTOR_EXTS, ["malla_vial_bogota"], MALLA_VIAL_FILE)),
        ("UPZ Bogotá", _discover_file(["upz"], VECTOR_EXTS, ["upz_bogota"], UPZ_SHAPE_FILE)),
        ("Sector catastral", _discover_file(["sector", "catastral"], VECTOR_EXTS, ["sector_catastral"], os.path.join(RAW_DIR, "sector_catastral.geojson"))),
    ]
    return [{"capa": name, "estado": "OK" if path else "NO ENCONTRADA", "ruta": path or ""} for name, path in items]


# ──────────────────────────────────────────────────────────────────────────────
# Carga de siniestros + cruce CSV maestro ↔ geometría
# ──────────────────────────────────────────────────────────────────────────────

def load_siniestros(filepath: str | None = None) -> gpd.GeoDataFrame:
    csv_path = filepath if filepath and os.path.exists(filepath) else find_master_siniestros_csv()
    geom_path = find_siniestros_geometry_file()

    print("[DataLoader] CSV maestro detectado:", csv_path or "NO")
    print("[DataLoader] Geometría de siniestros detectada:", geom_path or "NO")

    csv_df = None
    geom_gdf = None

    if csv_path:
        csv_df = _normalize_columns(_read_csv_auto(csv_path))
    if geom_path:
        try:
            geom_gdf = _read_vector_auto(geom_path)
        except Exception as exc:
            print(f"[DataLoader] AVISO: no pude leer la geometría de siniestros: {exc}")
            geom_gdf = None

    if csv_df is None and geom_gdf is None:
        print("[DataLoader] ERROR: No encontré CSV maestro ni geometría de siniestros. Usando datos sintéticos.")
        return _generate_synthetic_siniestros()

    # Si existe CSV maestro y geometría, se cruzan por CODIGO_ACCIDENTE ↔ CODIGO_ACC.
    if csv_df is not None and geom_gdf is not None:
        csv_key = _first_existing_col(csv_df, ["codigo_accidente", "codigo_acc", "cod_accidente", "id_accidente", "codigo"])
        geom_key = _first_existing_col(geom_gdf, ["codigo_acc", "codigo_accidente", "cod_accidente", "id_accidente", "codigo"])

        if csv_key and geom_key:
            csv_df["_join_codigo_acc"] = csv_df[csv_key].map(_norm_join_value)
            geom_tmp = geom_gdf[[geom_key, "geometry"]].copy()
            geom_tmp["_join_codigo_acc"] = geom_tmp[geom_key].map(_norm_join_value)
            geom_tmp = geom_tmp.drop_duplicates("_join_codigo_acc")
            merged = csv_df.merge(geom_tmp[["_join_codigo_acc", "geometry"]], on="_join_codigo_acc", how="left")
            matched = int(merged["geometry"].notna().sum())
            print(f"[DataLoader] Cruce CSV↔shape por {csv_key}↔{geom_key}: {matched:,}/{len(merged):,} registros con geometría")
            df = merged.drop(columns=["_join_codigo_acc"])
            source_crs = geom_gdf.crs or "EPSG:4326"
        else:
            print("[DataLoader] AVISO: no encontré columnas de código para cruzar CSV y shape. Intentaré usar coordenadas del CSV.")
            df = csv_df.copy()
            source_crs = "EPSG:4326"
    elif csv_df is not None:
        df = csv_df.copy()
        source_crs = "EPSG:4326"
    else:
        df = geom_gdf.copy()
        source_crs = geom_gdf.crs or "EPSG:4326"

    df = _clean_siniestros(df)
    gdf = _to_geodataframe(df, source_crs=source_crs)

    # Limpiar geometrías nulas si el cruce no encontró algunas.
    if "geometry" in gdf.columns:
        gdf = gdf[gdf.geometry.notna()].copy()

    if gdf.empty:
        print("[DataLoader] ERROR: la base quedó vacía después de limpiar/georreferenciar. Usando datos sintéticos.")
        return _generate_synthetic_siniestros()

    # Enriquecer con clima histórico si existe una fecha comparable.
    clima = load_clima_historico()
    if clima is not None and not clima.empty:
        gdf = attach_climate_to_siniestros(gdf, clima)

    try:
        gdf["geometry_utm"] = gdf.to_crs(epsg=32618).geometry
        _ = gdf.sindex
    except Exception:
        pass

    print(f"[DataLoader] OK: Siniestros cargados: {len(gdf):,} registros | columnas: {len(gdf.columns)}")
    return gdf


def _clean_siniestros(df: pd.DataFrame | gpd.GeoDataFrame) -> pd.DataFrame | gpd.GeoDataFrame:
    df = df.copy()

    # Crear columnas canónicas usadas por los agentes.
    df = _coalesce_columns(df, COLS.get("id_accidente", "CODIGO_ACCIDENTE"), ["codigo_accidente", "codigo_acc", "cod_accidente", "id_accidente", "codigo"])
    df = _coalesce_columns(df, COLS["lat"], ["lat", "latitud", "latitude", "y", "coord_y", "coordenada_y"])
    df = _coalesce_columns(df, COLS["lon"], ["lon", "longitud", "longitude", "x", "coord_x", "coordenada_x"])
    df = _coalesce_columns(df, COLS["fecha"], ["fecha_ocurrencia_acc", "fecha_accidente", "fecha", "date", "fecha_ocurrencia"])
    df = _coalesce_columns(df, COLS["hora"], ["hora_ocurrencia_acc", "hora_accidente", "hora", "time", "fecha_hora_acc"])
    df = _coalesce_columns(df, COLS["tipo"], ["clase_acc", "clase_accidente", "tipo", "clase", "tipo_accidente", "clase_siniestro"])
    df = _coalesce_columns(df, COLS["gravedad"], ["gravedad", "gravedad_accidente", "severity", "condicion", "estado"])
    df = _coalesce_columns(df, COLS["victima"], ["tipo_victima_consolidado", "victima", "tipo_victima", "condicion_victima", "actor_vial", "actor"])
    df = _coalesce_columns(df, COLS["localidad"], ["localidad", "nombre_localidad", "loc", "localidad_bogota"])
    if "upz" in COLS:
        df = _coalesce_columns(df, COLS["upz"], ["upz", "nombre_upz", "upz_nombre"])

    # Coordenadas numéricas cuando existan.
    for c in [COLS["lat"], COLS["lon"]]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Fechas: soporta epoch ms o texto.
    fecha_col = COLS["fecha"]
    if fecha_col in df.columns:
        serie = df[fecha_col]
        sample = serie.dropna().astype(str).str.strip().head(1)
        if len(sample) and sample.iloc[0].isdigit() and len(sample.iloc[0]) >= 12:
            df[fecha_col] = pd.to_datetime(pd.to_numeric(serie, errors="coerce"), unit="ms", errors="coerce")
        elif pd.api.types.is_numeric_dtype(serie):
            df[fecha_col] = pd.to_datetime(serie, unit="ms", errors="coerce")
        else:
            df[fecha_col] = pd.to_datetime(serie, errors="coerce", dayfirst=True)
        df["anio"] = df[fecha_col].dt.year
        df["mes"] = df[fecha_col].dt.month
        df["dia_semana"] = df[fecha_col].dt.day_name()
        df["fecha_dia"] = df[fecha_col].dt.date.astype(str)

    # Hora: extrae HH:MM o HH.
    hora_col = COLS["hora"]
    if hora_col in df.columns:
        h = df[hora_col]
        sample_h = h.dropna().astype(str).str.strip().head(1)
        if len(sample_h) and sample_h.iloc[0].isdigit() and len(sample_h.iloc[0]) >= 12:
            df[hora_col] = pd.to_datetime(pd.to_numeric(h, errors="coerce"), unit="ms", errors="coerce").dt.strftime("%H:%M")
        else:
            extracted = h.astype(str).str.extract(r"(\d{1,2}:\d{2})")[0]
            hour_only = h.astype(str).str.extract(r"\b(\d{1,2})\b")[0]
            df[hora_col] = extracted.fillna(hour_only.apply(lambda x: f"{int(x):02d}:00" if pd.notna(x) and str(x).isdigit() else None))

    # Gravedad normalizada.
    gravedad_col = COLS["gravedad"]
    if gravedad_col in df.columns:
        gn = df[gravedad_col].astype(str).map(_norm_text)
        def grav_num(x: str) -> int:
            if any(t in x for t in ["muerto", "fallecido", "fatal"]):
                return 3
            if any(t in x for t in ["herido", "lesionado"]):
                return 2
            return 1
        df["gravedad_num"] = gn.map(grav_num)
        df[gravedad_col] = df["gravedad_num"].map({3: "Muerto", 2: "Herido", 1: "Solo Daños"})
    elif "gravedad_num" not in df.columns:
        df["gravedad_num"] = 1
        df[gravedad_col] = "Solo Daños"

    # Texto limpio para variables categóricas clave.
    for c in [COLS.get("victima"), COLS.get("localidad"), COLS.get("tipo")]:
        if c and c in df.columns:
            df[c] = df[c].astype(str).str.strip()

    return df


def _to_geodataframe(df: pd.DataFrame | gpd.GeoDataFrame, source_crs: Any = "EPSG:4326") -> gpd.GeoDataFrame:
    if isinstance(df, gpd.GeoDataFrame):
        gdf = df.copy()
        if gdf.crs is None:
            gdf = gdf.set_crs(source_crs or "EPSG:4326", allow_override=True)
        if gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs(epsg=4326)
        return gdf

    if "geometry" in df.columns and df["geometry"].notna().any():
        # Si geometry es WKT, conviértala. Si ya viene de GeoPandas, se conserva.
        first = df.loc[df["geometry"].notna(), "geometry"].iloc[0]
        if isinstance(first, str):
            from shapely import wkt
            df["geometry"] = df["geometry"].apply(lambda x: wkt.loads(x) if isinstance(x, str) and x.strip() else None)
        gdf = gpd.GeoDataFrame(df, geometry="geometry", crs=source_crs or "EPSG:4326")
        if gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs(epsg=4326)
        return gdf

    lat, lon = COLS["lat"], COLS["lon"]
    if lat not in df.columns or lon not in df.columns:
        raise ValueError("No hay geometry ni columnas de latitud/longitud para georreferenciar siniestros.")

    tmp = df.dropna(subset=[lat, lon]).copy()
    tmp = tmp[(tmp[lat] > 3.5) & (tmp[lat] < 5.5) & (tmp[lon] > -75.0) & (tmp[lon] < -73.5)]
    return gpd.GeoDataFrame(tmp, geometry=gpd.points_from_xy(tmp[lon], tmp[lat]), crs="EPSG:4326")


# ──────────────────────────────────────────────────────────────────────────────
# Clima y capas auxiliares
# ──────────────────────────────────────────────────────────────────────────────

def load_clima_historico(filepath: str | None = None) -> Optional[pd.DataFrame]:
    path = filepath if filepath and os.path.exists(filepath) else find_clima_file()
    if not path:
        return None
    try:
        df = _normalize_columns(_read_csv_auto(path))
        date_col = _first_existing_col(df, ["fecha", "date", "time", "fecha_dia"])
        if date_col:
            df["fecha_dia"] = pd.to_datetime(df[date_col], errors="coerce", dayfirst=True).dt.date.astype(str)
        print(f"[DataLoader] OK: Clima histórico cargado: {len(df):,} filas")
        return df
    except Exception as exc:
        print(f"[DataLoader] AVISO: no pude cargar clima histórico: {exc}")
        return None


def attach_climate_to_siniestros(gdf: gpd.GeoDataFrame, clima_df: pd.DataFrame) -> gpd.GeoDataFrame:
    if "fecha_dia" not in gdf.columns or "fecha_dia" not in clima_df.columns:
        return gdf
    # Evitar duplicar columnas: prefijo clima_ para todo salvo fecha_dia.
    clima = clima_df.copy()
    rename = {c: f"clima_{c}" for c in clima.columns if c != "fecha_dia" and not str(c).startswith("clima_")}
    clima = clima.rename(columns=rename).drop_duplicates("fecha_dia")
    before_cols = set(gdf.columns)
    out = gdf.merge(clima, on="fecha_dia", how="left")
    new_cols = [c for c in out.columns if c not in before_cols]
    if new_cols:
        print(f"[DataLoader] Clima unido a siniestros por fecha_dia: {len(new_cols)} columnas climáticas")
    return gpd.GeoDataFrame(out, geometry="geometry", crs=gdf.crs)


def _load_vector_layer(name: str, tokens: list[str], preferred: list[str], explicit: str | None = None) -> Optional[gpd.GeoDataFrame]:
    path = _discover_file(tokens, VECTOR_EXTS, preferred, explicit)
    if not path:
        print(f"[DataLoader] AVISO: {name} no encontrada.")
        return None
    try:
        gdf = _read_vector_auto(path)
        print(f"[DataLoader] OK: {name} cargada: {len(gdf):,} elementos | {path}")
        return gdf
    except Exception as exc:
        print(f"[DataLoader] AVISO: no pude cargar {name}: {exc}")
        return None


def load_pois(filepath: str | None = None) -> Optional[gpd.GeoDataFrame]:
    return _load_vector_layer("POI Bogotá", ["poi"], ["poi_bogota", "puntos_interes_bogota"], filepath or find_poi_file())


def load_camaras(filepath: str = CAMARAS_FILE) -> Optional[gpd.GeoDataFrame]:
    return _load_vector_layer("Cámaras salvavidas", ["camara", "salvavida"], ["camaras_salvavidas"], filepath)


def load_semaforos(filepath: str = SEMAFOROS_FILE) -> Optional[gpd.GeoDataFrame]:
    return _load_vector_layer("Red semafórica", ["semafor"], ["red_semaforica", "semaforos"], filepath)


def load_malla_vial(filepath: str = MALLA_VIAL_FILE) -> Optional[gpd.GeoDataFrame]:
    return _load_vector_layer("Malla vial", ["malla", "vial"], ["malla_vial_bogota"], filepath)


def load_upz(filepath: str = UPZ_SHAPE_FILE) -> Optional[gpd.GeoDataFrame]:
    return _load_vector_layer("UPZ", ["upz"], ["upz_bogota"], filepath)


def load_sector_catastral(filepath: str = os.path.join(RAW_DIR, "sector_catastral.geojson")) -> Optional[gpd.GeoDataFrame]:
    return _load_vector_layer("Sector catastral", ["sector", "catastral"], ["sector_catastral"], filepath)


def load_demografia(filepath: str = os.path.join(PROCESSED_DIR, "actores_demografia.csv")) -> Optional[pd.DataFrame]:
    if not os.path.exists(filepath):
        # No es obligatoria si el maestro ya trae categorías.
        return None
    try:
        return _normalize_columns(_read_csv_auto(filepath))
    except Exception:
        return None


# ──────────────────────────────────────────────────────────────────────────────
# Datos sintéticos sólo como último recurso
# ──────────────────────────────────────────────────────────────────────────────

def _generate_synthetic_siniestros() -> gpd.GeoDataFrame:
    import numpy as np
    from datetime import datetime, timedelta

    np.random.seed(42)
    n = 1200
    hotspots = [
        (4.6872, -74.0565, "Kennedy"),
        (4.7186, -74.0638, "Engativá"),
        (4.6097, -74.0817, "Bosa"),
        (4.6641, -74.0890, "Fontibón"),
        (4.7545, -74.0449, "Suba"),
        (4.6351, -74.0826, "Ciudad Bolívar"),
    ]
    lats, lons, localidades = [], [], []
    for _ in range(n):
        hs = hotspots[np.random.choice(len(hotspots))]
        lats.append(hs[0] + np.random.normal(0, 0.015))
        lons.append(hs[1] + np.random.normal(0, 0.015))
        localidades.append(hs[2])
    fechas = [datetime(2018, 1, 1) + timedelta(days=int(d)) for d in np.random.uniform(0, 365 * 6, n)]
    gravedades = np.random.choice(["Solo Daños", "Herido", "Muerto"], n, p=[.55, .40, .05])
    df = pd.DataFrame({
        COLS.get("id_accidente", "CODIGO_ACCIDENTE"): [f"DEMO_{i}" for i in range(n)],
        COLS["lat"]: lats,
        COLS["lon"]: lons,
        COLS["fecha"]: fechas,
        COLS["hora"]: [f"{h:02d}:00" for h in np.random.randint(0, 24, n)],
        COLS["tipo"]: np.random.choice(["Choque", "Atropello", "Caída de Ocupante", "Volcamiento"], n),
        COLS["gravedad"]: gravedades,
        COLS["victima"]: np.random.choice(["Conductor", "Pasajero", "Peatón", "Ciclista", "Motociclista"], n),
        COLS["localidad"]: localidades,
    })
    df = _clean_siniestros(df)
    gdf = _to_geodataframe(df)
    gdf["_datos_sinteticos"] = True
    return gdf
