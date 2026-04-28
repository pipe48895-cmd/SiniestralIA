import pandas as pd
EXCEL_PATH = r"c:\Users\filip\siniestralidad_bogota\data\raw\siniestros_viales_consolidados_bogota_dc.xlsx"
xls = pd.ExcelFile(EXCEL_PATH)
df_dict = pd.read_excel(xls, 'DICCIONARIO')
print("Columnas en DICCIONARIO:", df_dict.columns.tolist())
