import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
from datetime import datetime
import logging
import re

from forecasting.hybrid_ensemble_engine import HybridEnsembleEngine
from agents.inventory_agent import InventoryAgent
from utils.inventory_manager import InventoryManager

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

class AdvancedOrchestratorAgent:
    def __init__(self, model_name: str = "qwen2.5:7b"):
        self.engine = HybridEnsembleEngine(
            horizon_default=30,
            min_train_days=120,
            n_folds=5,
            step_size=7,
            alpha=0.1,
            use_stacking=False
        )
        self.agent = InventoryAgent(model_name=model_name)
        self.inventory_manager = InventoryManager()

    def _extract_product_id(self, query: str, df: pd.DataFrame) -> Optional[str]:
        # robust fallback without LLM
        valid = df['product_id'].astype(str).unique().tolist()
        for pid in valid[:500]:
            if pid.lower() in query.lower():
                return pid
        return valid[0] if valid else None

    def process_forecast_request(
        self,
        user_query: str,
        df: pd.DataFrame,
        store_id: str = "S001",
        current_stock: Optional[float] = None,
        lead_time: int = 7,
        unit_cost: float = 10.0,
        horizon: int = 30,
        run_backtest: bool = True
    ) -> Dict[str, Any]:

        # Filter store if exists
        d = df.copy()
        if 'store_id' in d.columns and store_id:
            d = d[d['store_id'] == store_id].copy()

        product_id = self._extract_product_id(user_query, d)
        if not product_id:
            return {"status": "error", "error": "No product_id found.", "timestamp": datetime.now().isoformat()}

        prod = d[d['product_id'] == product_id].copy()
        if prod.empty:
            return {"status": "error", "error": f"No data for product {product_id}", "timestamp": datetime.now().isoformat()}

        # Aggregate daily
        prod['date'] = pd.to_datetime(prod['date'])
        daily = prod.groupby('date', as_index=False).agg({'units_sold': 'sum'}).sort_values('date')

        if len(daily) < 60:
            logger.warning("Low history length; expect lower accuracy.")

        backtest_summary = None
        if run_backtest and len(daily) >= 150:
            bt = self.engine.backtest_and_fit(daily, horizon=horizon, date_col="date", target_col="units_sold")
            backtest_summary = bt

        # Predict
        fr = self.engine.predict(daily, horizon=horizon, date_col="date", target_col="units_sold")
        forecast_payload = {
            "model": fr.model_name,
            "dates": fr.dates,
            "yhat": fr.yhat,
            "lower": fr.yhat_lower,
            "upper": fr.yhat_upper,
            "weights_by_bucket": fr.fit_info.get("weights_by_bucket", {})
        }

        # Referee LLM governance (optional, only if backtest exists)
        referee_notes = None
        if backtest_summary and "backtests" in backtest_summary:
            # quick disagreement metric for governance
            referee_context = {
                "backtest_avg_metrics": {
                    k: v.get("avg_metrics") for k, v in backtest_summary["backtests"].items()
                },
                "weights_by_bucket": fr.fit_info.get("weights_by_bucket", {}),
                "history_len": int(len(daily)),
                "horizon": horizon
            }
            referee_notes = self.agent.referee_ensemble(referee_context)

        # Inventory analysis
        inventory_metrics = None
        alerts = []
        if current_stock is not None:
            # inventory_manager expects forecast_data; adapt format
            forecast_df = pd.DataFrame({
                "date": pd.to_datetime(fr.dates),
                "yhat": fr.yhat
            })
            inventory_metrics, alerts = self.inventory_manager.analyze_product(
                product_id=product_id,
                store_id=store_id,
                historical_data=daily.rename(columns={"date": "date", "units_sold": "units_sold"}),
                current_stock=current_stock,
                forecast_data=forecast_df,
                unit_cost=unit_cost,
                lead_time=lead_time
            )

        # Report
        report = self.agent.generate_report_es(
            product_id=product_id,
            store_id=store_id,
            forecast_result=forecast_payload,
            backtest_summary=backtest_summary,
            inventory_summary=inventory_metrics.to_dict() if inventory_metrics else None,
            referee_notes=referee_notes
        )

        return {
            "status": "success",
            "product_id": product_id,
            "store_id": store_id,
            "horizon": horizon,
            "forecast": forecast_payload,
            "backtest": backtest_summary,
            "referee": referee_notes,
            "inventory_metrics": inventory_metrics.to_dict() if inventory_metrics else None,
            "alerts": [a.to_dict() for a in alerts] if alerts else [],
            "final_report": report,
            "timestamp": datetime.now().isoformat()
        }
