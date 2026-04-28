# -*- coding: utf-8 -*-
"""
ResponseSynthesizerAgent: usa el LLM local sólo para redactar mejor.

La evidencia ya viene calculada por pandas/geopandas. Este agente NO debe crear
cifras nuevas; únicamente convierte el resultado técnico en una respuesta fluida.
Si Ollama no está disponible, devuelve la respuesta base del EvidenceEngine.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from agents.base_agent import BaseAgent

try:
    from config import USE_LLM_SYNTHESIS
except Exception:
    USE_LLM_SYNTHESIS = True


class ResponseSynthesizerAgent(BaseAgent):
    NAME = "ResponseSynthesizerAgent"
    SYSTEM_PROMPT = """
Eres un analista senior de siniestralidad vial para Bogotá. Redactas respuestas claras,
concretas y basadas estrictamente en evidencia calculada.

Reglas obligatorias:
- No inventes cifras, zonas, porcentajes, capas ni conclusiones.
- Usa únicamente la evidencia JSON suministrada.
- Responde primero la pregunta de forma directa.
- Integra texto, clima, zona, actor vial e infraestructura sólo si aparecen en la evidencia.
- No hagas listas largas salvo que ayuden a entender la decisión.
- Si la evidencia es insuficiente, dilo con claridad.
"""

    def synthesize(self, query: str, result: Dict[str, Any]) -> str:
        base = result.get("respuesta", "")
        # V4: se lee en cada pregunta para que el toggle de Streamlit funcione sin reiniciar.
        use_llm = os.getenv("USE_LLM_SYNTHESIS", "0").strip() not in ["0", "false", "False", "no", "NO"]
        if not use_llm:
            return base

        evidence = {
            "pregunta": query,
            "intencion": result.get("intent"),
            "plan": result.get("analysis_plan"),
            "filtros": result.get("filters_applied"),
            "unidad_espacial": result.get("spatial_unit"),
            "estadisticas": result.get("stats"),
            "tablas": result.get("tables"),
            "respuesta_base": base,
        }
        # Evitar prompts gigantes si hay muchas tablas. Menos caracteres = menos demora.
        try:
            evidence_txt = json.dumps(evidence, ensure_ascii=False, default=str)[:6500]
        except Exception:
            evidence_txt = str(evidence)[:12000]

        prompt = f"""
Pregunta del usuario:
{query}

Evidencia calculada por el motor geoespacial y estadístico:
{evidence_txt}

Redacta una respuesta final en español, fluida y concisa. Debe explicar qué datos se usaron,
qué cruces se hicieron y por qué el mapa/gráficas respaldan la respuesta. No inventes cifras.
""".strip()

        text = self._ask_llm(prompt)
        if not text or text.startswith("❌") or text.startswith("⚠️") or "Error comunicándose" in text:
            return base
        return text.strip()
