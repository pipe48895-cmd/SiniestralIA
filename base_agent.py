"""
Agente Base — todos los agentes heredan de aquí.
Encapsula la llamada al LLM local (Ollama).
"""
import requests, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT


class BaseAgent:
    """Agente base con comunicación a Ollama."""

    NAME = "BaseAgent"
    SYSTEM_PROMPT = """
Eres un Experto Senior en Siniestralidad Vial de Bogotá. Tu objetivo es responder de forma DIRECTA, CONCRETA y BASADA EN DATOS.
- NO uses estructuras rígidas de reporte (puntos 1, 2, 3...).
- NO saludes ni hagas introducciones largas.
- Responde la pregunta en el primer párrafo usando los datos técnicos proporcionados.
- Integra los sectores, la población vulnerable (edad/sexo) y el clima en una narrativa fluida.
- Si no tienes datos suficientes, sé honesto y dilo de inmediato.
"""

    def __init__(self, model: str = OLLAMA_MODEL):
        self.model = model
        self.base_url = OLLAMA_BASE_URL

    def _ask_llm(self, prompt: str, context: str = "", think: bool = False) -> str:
        """
        Envía un prompt al LLM local vía Ollama.
        """
        full_prompt = f"CONTEXTO TÉCNICO:\n{context}\n\nINSTRUCCIÓN: Genera el reporte completo basado en estos datos. {prompt}".strip() if context else prompt

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user",   "content": full_prompt},
            ],
            "stream": False,
            "options": {
                "num_ctx": 4096,
                "temperature": 0.1,
                "num_predict": 2048,    # Máxima capacidad para evitar cortes finales
            },
        }

        try:
            r = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=OLLAMA_TIMEOUT,
            )
            r.raise_for_status()
            return r.json()["message"]["content"].strip()
        except requests.exceptions.Timeout:
            return "⚠️ El LLM no respondió a tiempo. Intenta de nuevo o usa un modelo más pequeño."
        except Exception as e:
            return f"❌ Error comunicándose con Ollama: {e}"

    def run(self, query: str, data: dict = None) -> dict:
        """Cada agente implementa su propia logica aqui."""
        raise NotImplementedError

    @classmethod
    def warmup(cls, model: str = OLLAMA_MODEL):
        """Pre-carga el modelo en GPU para que la primera consulta sea rapida."""
        try:
            requests.post(
                f"{OLLAMA_BASE_URL}/api/chat",
                json={"model": model, "messages": [{"role": "user", "content": "hola"}],
                      "stream": False, "options": {"num_predict": 1}},
                timeout=30,
            )
            print(f"[Warmup] Modelo {model} cargado en memoria")
        except Exception:
            print(f"[Warmup] No se pudo pre-cargar {model}")
