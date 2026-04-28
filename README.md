# SiniestralIA Bogotá — Sistema Multi-Agente de IA

> **Entrega:** 29 de abril de 2026  
> **Dominio:** Siniestralidad vial en Bogotá D.C.  
> **Ejecución:** 100% local (sin costos de API ni datos externos sensibles)

---

## 🗂️ Estructura del Proyecto

```
siniestralidad_bogota/
├── agents/
│   ├── base_agent.py          # Clase base con comunicación Ollama
│   ├── orchestrator.py        # Agente coordinador (enruta preguntas)
│   ├── risk_agent.py          # ¿Qué zona tiene mayor riesgo?
│   ├── population_agent.py    # ¿Qué población es vulnerable?
│   ├── mitigation_agent.py    # ¿Qué mecanismos reducen accidentes?
│   └── priority_agent.py      # ¿Cómo priorizar en el PO?
├── tools/
│   ├── data_loader.py         # Carga CSV siniestros + GeoJSON
│   ├── weather_tool.py        # Open-Meteo (sin API key)
│   ├── osm_tool.py            # POI desde OpenStreetMap
│   └── map_tool.py            # Cartografía temática (Folium)
├── data/
│   ├── raw/                   # ← PON TUS ARCHIVOS AQUÍ
│   │   ├── siniestros_bogota.csv
│   │   ├── malla_vial_bogota.geojson
│   │   └── upz_bogota.geojson
│   └── processed/             # Caché automático (POI, etc.)
├── maps/output/               # Mapas HTML generados
├── app/
│   └── streamlit_app.py       # Interfaz web
├── config.py                  # Configuración central
├── requirements.txt
└── iniciar.bat                # ← EJECUTAR ESTO
```

---

## 📦 Datos Requeridos

Copia tus archivos a `data/raw/` con estos nombres:

| Archivo | Descripción | Fuente |
|---|---|---|
| `siniestros_bogota.csv` | Histórico accidentes desde 2015 | Tu archivo |
| `malla_vial_bogota.geojson` | Red vial Bogotá | Tu archivo (.shp también funciona) |
| `upz_bogota.geojson` | Límites de UPZ | IDECA o Datos Abiertos Bogotá |

> **Sin archivos:** El sistema usa datos sintéticos realistas de demostración automáticamente.

---

## 🚀 Inicio Rápido

```batch
# Doble clic en:
iniciar.bat
```

O manualmente:
```powershell
.\venv\Scripts\activate
streamlit run app\streamlit_app.py
```

Abrir en el navegador: **http://localhost:8501**

---

## 🤖 Agentes y Preguntas

| Pregunta | Agente Activado | Mapa Generado |
|---|---|---|
| ¿Qué zona tiene mayor probabilidad de accidente? | RiskAgent | Mapa de calor |
| ¿Qué población es vulnerable? | PopulationAgent | Mapa de vulnerabilidad |
| ¿Qué mecanismos pueden reducir accidentes? | MitigationAgent | Mapa de calor |
| ¿Cómo priorizar en el PO? | PriorityAgent | Coroplético por UPZ |

---

## ⚙️ Configuración

Editar `config.py` para ajustar:
- **Modelo LLM:** `OLLAMA_MODEL` (default: `qwen3:4b`)
- **Nombres de columnas** del CSV: sección `COLS`
- **Pesos de priorización:** `PRIORITY_WEIGHTS`

---

## 🌐 Fuentes de Datos Externas (automáticas)

- **Clima:** [Open-Meteo](https://open-meteo.com/) — Sin API key, gratuito
- **POI:** [OpenStreetMap](https://www.openstreetmap.org/) vía OSMnx
- **LLM:** Ollama local (qwen3:4b, llama3, qwen2.5)
