from utils.llm_client import LLMClient
import pandas as pd
from typing import Dict, Any, Optional

class InventoryAgent:
    def __init__(self, model_name: str = "qwen2.5:7b"):
        self.llm = LLMClient(model_name)

    def referee_ensemble(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Input: metrics, diagnostics, model disagreement
        Output: JSON with bounded adjustments, flags, rationale
        """
        prompt = f"""
Devuelve SOLO JSON válido.

Eres un agente "Referee" de modelos de pronóstico.
Tu objetivo: gobernanza y control de calidad, NO generar pronósticos numéricos.

CONTEXTO (JSON):
{context}

DEVUELVE ESTE JSON:
{{
  "disable_models": [""],
  "weight_overrides": {{"H1_1_7": {{}}, "H2_8_14": {{}}, "H3_15_30": {{}}}},
  "anomaly_flags": [""],
  "notes_es": ""
}}

REGLAS:
- weight_overrides: valores entre 0 y 1; suma ~1 por bucket si propones cambios.
- Si no hay problemas, devuelve listas vacías y objetos vacíos.
"""
        out = self.llm.generate_json(prompt)
        return out or {"disable_models": [], "weight_overrides": {}, "anomaly_flags": [], "notes_es": "No se pudo parsear JSON."}

    def generate_report_es(
        self,
        product_id: str,
        store_id: str,
        forecast_result: Dict[str, Any],
        backtest_summary: Optional[Dict[str, Any]] = None,
        inventory_summary: Optional[Dict[str, Any]] = None,
        referee_notes: Optional[Dict[str, Any]] = None
    ) -> str:
        prompt = f"""
Eres un analista senior de demanda e inventario. Responde SOLO en ESPAÑOL y en Markdown.

PRODUCTO: {product_id}
TIENDA: {store_id}

PRONÓSTICO (Ensemble cuantitativo):
{forecast_result}

BACKTEST (si existe):
{backtest_summary}

INVENTARIO (si existe):
{inventory_summary}

NOTAS REFEREE (si existe):
{referee_notes}

TAREA:
- Explica el pronóstico y su incertidumbre (intervalos).
- Resume desempeño del backtest y por qué el ensemble es confiable.
- Si hay anomalías, indícalas.
- Recomienda acciones concretas (en unidades y fechas).
"""
        txt = self.llm.generate_response(prompt)
        return txt or "## Error\n\nNo se pudo generar el reporte."
