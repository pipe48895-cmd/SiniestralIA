import pandas as pd
import geopandas as gpd
import os

excel_path = "data/raw/siniestros_viales_consolidados_bogota_dc.xlsx"
shp_path = "data/raw/historico_siniestros/Historico_Siniestros_Bogota_D.C_.shp"
output_path = "data/processed/siniestros_completos.csv"

print("Cargando IDs de todas las fuentes...")
xl = pd.ExcelFile(excel_path)

# Obtener sets de IDs
ids_sin = set(pd.read_excel(excel_path, sheet_name="SINIESTROS", usecols=["CODIGO_ACCIDENTE"])["CODIGO_ACCIDENTE"])
ids_act = set(pd.read_excel(excel_path, sheet_name="ACTOR_VIAL", usecols=["CODIGO_ACCIDENTE"])["CODIGO_ACCIDENTE"])
ids_veh = set(pd.read_excel(excel_path, sheet_name="VEHICULOS", usecols=["CODIGO_ACCIDENTE"])["CODIGO_ACCIDENTE"])
ids_hip = set(pd.read_excel(excel_path, sheet_name="HIPOTESIS", usecols=["CODIGO_ACCIDENTE"])["CODIGO_ACCIDENTE"])

print("Cargando Shapefile histórico...")
gdf_shp = gpd.read_file(shp_path)
ids_shp = set(gdf_shp["CODIGO_ACC"])

print("Calculando intersección de IDs...")
complete_ids = ids_sin.intersection(ids_act).intersection(ids_veh).intersection(ids_hip).intersection(ids_shp)
print(f"Total IDs completos encontrados: {len(complete_ids)}")

if len(complete_ids) == 0:
    print("¡ERROR! No se encontraron IDs comunes en todas las fuentes.")
else:
    print("Consolidando datos completos...")
    # Leer datos completos de las hojas para los IDs seleccionados
    # (Usamos chunking o filtros si fuera muy pesado, pero 200k es manejable en RAM si solo seleccionamos IDs)
    
    # 1. Base de Siniestros (filtrada)
    df_sin_full = pd.read_excel(excel_path, sheet_name="SINIESTROS")
    df_sin_filtered = df_sin_full[df_sin_full["CODIGO_ACCIDENTE"].isin(complete_ids)]
    
    # 2. Actores (filtrada y agrupada)
    df_act_full = pd.read_excel(excel_path, sheet_name="ACTOR_VIAL")
    df_act_filtered = df_act_full[df_act_full["CODIGO_ACCIDENTE"].isin(complete_ids)]
    df_act_agg = df_act_filtered.groupby("CODIGO_ACCIDENTE")["CONDICION"].apply(lambda x: ",".join(sorted(set(x.astype(str))))).reset_index()
    df_act_agg.columns = ["CODIGO_ACCIDENTE", "TIPO_VICTIMA_CONSOLIDADO"]
    
    # Merge
    df_merged = pd.merge(df_sin_filtered, df_act_agg, on="CODIGO_ACCIDENTE", how="inner")
    
    # 3. Traer Geometría real del Shapefile
    # Renombrar CODIGO_ACC a CODIGO_ACCIDENTE para el merge
    gdf_shp = gdf_shp.rename(columns={"CODIGO_ACC": "CODIGO_ACCIDENTE"})
    # Solo necesitamos geometry y quiza algun campo extra del shape
    df_final = pd.merge(df_merged, gdf_shp[["CODIGO_ACCIDENTE", "geometry"]], on="CODIGO_ACCIDENTE", how="inner")
    
    print(f"Guardando {len(df_final)} registros en {output_path}...")
    df_final.to_csv(output_path, index=False)
    print("¡Proceso de datos completos finalizado!")
