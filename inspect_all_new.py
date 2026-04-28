import pandas as pd
import geopandas as gpd
import os

excel_path = "data/raw/siniestros_viales_consolidados_bogota_dc.xlsx"
xl = pd.ExcelFile(excel_path)

print("--- DICCIONARIO ---")
dict_df = pd.read_excel(excel_path, sheet_name="DICCIONARIO")
# Filtrar por campo CONDICION (Actor)
actor_map = dict_df[dict_df["CAMPO"] == "CONDICION"][["CODIGO", "DESCRIPCION"]]
print(actor_map)

print("\n--- CAMARAS SALVAVIDAS ---")
camaras = gpd.read_file("data/raw/camaras_salvavidas/Camaras_Salvavidas_Bogota.shp")
print(camaras.columns.tolist())
print(camaras.head(2))

print("\n--- RED SEMAFORICA ---")
# Buscar archivo dentro de red_semaforica
semaforos_dir = "data/raw/red_semaforica"
for root, dirs, files in os.walk(semaforos_dir):
    for f in files:
        if f.endswith(".shp") or f.endswith(".geojson"):
            path = os.path.join(root, f)
            print(f"Reading: {path}")
            gdf = gpd.read_file(path)
            print(gdf.columns.tolist())
            print(gdf.head(2))
