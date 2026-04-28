import pandas as pd
import os
import sys

# Forzar encoding para evitar errores en Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Rutas
EXCEL_PATH = r"c:\Users\filip\siniestralidad_bogota\data\raw\siniestros_viales_consolidados_bogota_dc.xlsx"
OUTPUT_PATH = r"c:\Users\filip\siniestralidad_bogota\data\processed\siniestros_final_maestro.csv"

def generate_master_csv():
    print("--- Iniciando generacion del Dataset Maestro ---")
    
    # 1. Cargar Hojas
    print("Leyendo hojas del Excel (esto puede tardar)...")
    xls = pd.ExcelFile(EXCEL_PATH)
    df_siniestros = pd.read_excel(xls, 'SINIESTROS')
    df_actores = pd.read_excel(xls, 'ACTOR_VIAL')
    df_dict = pd.read_excel(xls, 'DICCIONARIO')

    # 2. Construir Diccionario de Mapeo
    # Estructura: CAMPO, CODIGO, DESCRIPCION
    print("Construyendo diccionarios de traduccion...")
    mapping = {}
    for _, row in df_dict.iterrows():
        campo = str(row['CAMPO']).strip()
        valor = row['CODIGO']
        desc = str(row['DESCRIPCION']).strip()
        
        if campo not in mapping:
            mapping[campo] = {}
        mapping[campo][valor] = desc

    # 3. Traducir Columnas en Siniestros
    # Columnas detectadas en SINIESTROS que tienen codigos: 
    # GRAVEDAD, CLASE_ACCIDENTE, CHOQUE, OBJETO_FIJO, DISEÑO_LUGAR
    cols_to_translate_sin = ['GRAVEDAD', 'CLASE_ACCIDENTE', 'CHOQUE', 'OBJETO_FIJO', 'DISEÑO_LUGAR']
    for col in cols_to_translate_sin:
        if col in df_siniestros.columns and col in mapping:
            print(f"Traduciendo {col} en Siniestros...")
            df_siniestros[col] = df_siniestros[col].map(mapping[col]).fillna(df_siniestros[col])

    # 4. Traducir Columnas en Actores
    # Columnas detectadas en ACTOR_VIAL: SEXO, ESTADO, CONDICION
    cols_to_translate_act = ['SEXO', 'ESTADO', 'CONDICION']
    for col in cols_to_translate_act:
        if col in df_actores.columns and col in mapping:
            print(f"Traduciendo {col} en Actores...")
            df_actores[col] = df_actores[col].map(mapping[col]).fillna(df_actores[col])

    # 5. Unificar Siniestros y Actores
    print("Unificando Siniestros y Actores (Merge)...")
    # Mantener todas las columnas de Siniestros y añadir las de Actores
    df_master = pd.merge(
        df_siniestros, 
        df_actores[['CODIGO_ACCIDENTE', 'EDAD', 'SEXO', 'ESTADO', 'CONDICION']], 
        on='CODIGO_ACCIDENTE', 
        how='left'
    )

    # 6. Guardar CSV Final
    print(f"Guardando CSV maestro en: {OUTPUT_PATH}")
    df_master.to_csv(OUTPUT_PATH, index=False, encoding='utf-8-sig')
    print(f"FINALIZADO: {len(df_master):,} registros generados con exito.")

if __name__ == "__main__":
    generate_master_csv()
