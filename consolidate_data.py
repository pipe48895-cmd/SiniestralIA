import pandas as pd
import os

excel_path = "data/raw/siniestros_viales_consolidados_bogota_dc.xlsx"
output_path = "data/processed/siniestros_consolidados.csv"

if not os.path.exists("data/processed"):
    os.makedirs("data/processed")

print("Leyendo Excel (esto puede tardar)...")
# Leer Siniestros
df_sin = pd.read_excel(excel_path, sheet_name="SINIESTROS")
# Leer Actores
df_act = pd.read_excel(excel_path, sheet_name="ACTOR_VIAL")

print("Procesando actores...")
# Agrupar actores por accidente para tener una lista de tipos por siniestro
# Usamos set() para evitar duplicados si hay varios conductores
df_act_agg = df_act.groupby("CODIGO_ACCIDENTE")["CONDICION"].apply(lambda x: ",".join(sorted(set(x.astype(str))))).reset_index()
df_act_agg.columns = ["CODIGO_ACCIDENTE", "TIPO_VICTIMA_CONSOLIDADO"]

print("Cruzando datos...")
# Join
df_merged = pd.merge(df_sin, df_act_agg, on="CODIGO_ACCIDENTE", how="left")

# Llenar nulos si no hay actores registrados
df_merged["TIPO_VICTIMA_CONSOLIDADO"] = df_merged["TIPO_VICTIMA_CONSOLIDADO"].fillna("NO ESPECIFICADO")

print(f"Guardando en {output_path}...")
df_merged.to_csv(output_path, index=False)
print("¡Consolidación completa!")
