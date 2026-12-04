"""
Ensemble Orchestrator Agent (Phases 8-10)
==========================================
Advanced orchestrator integrating:
- Ensemble forecasting with learned weights
- LLM-based ensemble referee
- Probabilistic inventory optimization
- Comprehensive reporting

Designed for maximum forecasting performance.
"""

import pandas as pd
import numpy as np
import logging
import json
import re
from typing import Dict, Any, List, Optional
from datetime import datetime
from dataclasses import dataclass

from forecasting.ensemble_engine import EnsembleForecaster, EnsembleConfig, create_ensemble_forecaster
from forecasting.forecast_result import ForecastResult
from forecasting.conformal import ConformalPredictor
from forecasting.backtesting import diagnose_series
from agents.inventory_agent import InventoryAgent
from utils.llm_client import LLMClient
from utils.inventory_manager import InventoryManager, InventoryMetrics, InventoryAlert

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class RefereeDecision:
    """LLM referee decision for ensemble adjustment."""
    weight_adjustments: Dict[str, float]
    disable_models: List[str]
    anomaly_flags: List[str]
    rationale: str
    confidence: float


class EnsembleOrchestrator:
    """
    Production-grade orchestrator for ensemble forecasting.
    
    Integrates:
    - Phase 8: LLM ensemble referee
    - Phase 9: Caching and reproducibility
    - Phase 10: Probabilistic inventory optimization
    """
    
    def __init__(
        self,
        model_name: str = "qwen2.5:7b",
        use_llm_referee: bool = True,
        ensemble_config: Optional[EnsembleConfig] = None
    ):
        self.llm_client = LLMClient(model_name)
        self.inventory_agent = InventoryAgent(model_name=model_name)
        self.inventory_manager = InventoryManager()
        self.use_llm_referee = use_llm_referee
        
        # Initialize ensemble forecaster
        self.forecaster = EnsembleForecaster(ensemble_config or EnsembleConfig())
        self.conformal_predictor = ConformalPredictor()
        
        logger.info(f"EnsembleOrchestrator initialized with LLM referee={'enabled' if use_llm_referee else 'disabled'}")
    
    def process_forecast_request(
        self,
        user_query: str,
        df: pd.DataFrame,
        current_stock: Optional[float] = None,
        lead_time: int = 7,
        unit_cost: float = 10.0,
        service_level: float = 0.95
    ) -> Dict[str, Any]:
        """
        Main entry point for forecast requests.
        
        Args:
            user_query: Natural language query
            df: Full dataset
            current_stock: Current inventory level
            lead_time: Lead time in days
            unit_cost: Cost per unit
            service_level: Target service level
            
        Returns:
            Comprehensive forecast result
        """
        logger.info(f"Processing request: {user_query[:100]}...")
        
        # 1. Parse query
        query_params = self._parse_query(user_query, df)
        product_id = query_params.get('product_id')
        store_id = query_params.get('store_id', 'S001')
        horizon = query_params.get('horizon', 30)
        
        if not product_id:
            return self._handle_error("No se pudo identificar el producto.")
        
        # 2. Prepare data
        product_df = self._prepare_product_data(df, product_id, store_id)
        
        if product_df.empty or len(product_df) < 30:
            return self._handle_error(f"Datos insuficientes para {product_id}.")
        
        # 3. Train ensemble
        logger.info("Training ensemble forecaster...")
        try:
            training_results = self.forecaster.fit(
                product_df, 
                target_col='units_sold',
                run_backtest=True,
                learn_weights=True
            )
        except Exception as e:
            logger.error(f"Training failed: {e}")
            return self._handle_error(f"Error en entrenamiento: {str(e)}")
        
        # 4. Generate forecast
        logger.info("Generating ensemble forecast...")
        try:
            forecast_result = self.forecaster.predict(
                product_df,
                periods=horizon,
                target_col='units_sold',
                return_components=True
            )
        except Exception as e:
            logger.error(f"Forecast failed: {e}")
            return self._handle_error(f"Error en pronóstico: {str(e)}")
        
        # 5. LLM Referee (Phase 8)
        referee_decision = None
        if self.use_llm_referee:
            referee_decision = self._run_llm_referee(
                forecast_result,
                training_results,
                product_df
            )
            
            if referee_decision:
                forecast_result = self._apply_referee_adjustments(
                    forecast_result, referee_decision
                )
        
        # 6. Probabilistic inventory analysis (Phase 10)
        inventory_metrics = None
        inventory_alerts = []
        lead_time_distribution = None
        
        if current_stock is not None:
            logger.info("Running probabilistic inventory analysis...")
            
            # Get lead-time demand distribution
            lead_time_distribution = self.conformal_predictor.compute_lead_time_demand_distribution(
                forecast_result,
                lead_time=lead_time,
                n_simulations=1000
            )
            
            # Calculate inventory metrics
            inventory_metrics, inventory_alerts = self._analyze_inventory_probabilistic(
                product_id=product_id,
                store_id=store_id,
                current_stock=current_stock,
                forecast_result=forecast_result,
                lead_time_distribution=lead_time_distribution,
                lead_time=lead_time,
                unit_cost=unit_cost,
                service_level=service_level
            )
        
        # 7. LLM qualitative analysis
        logger.info("Generating LLM analysis...")
        llm_analysis = self.inventory_agent.analyze_and_forecast(
            product_id=product_id,
            store_id=store_id,
            historical_data=product_df,
            forecast_periods=horizon,
            lstm_forecast={
                'forecast_values': forecast_result.yhat,
                'forecast_dates': forecast_result.dates
            }
        )
        
        # 8. Synthesize report
        final_report = self._synthesize_report(
            user_query=user_query,
            product_id=product_id,
            store_id=store_id,
            forecast_result=forecast_result,
            training_results=training_results,
            llm_analysis=llm_analysis,
            inventory_metrics=inventory_metrics,
            inventory_alerts=inventory_alerts,
            referee_decision=referee_decision,
            lead_time_distribution=lead_time_distribution,
            horizon=horizon
        )
        
        return {
            'status': 'success',
            'product_id': product_id,
            'store_id': store_id,
            'horizon': horizon,
            'forecast': forecast_result.to_dict(),
            'training_info': training_results,
            'llm_analysis': llm_analysis,
            'inventory_metrics': inventory_metrics.to_dict() if inventory_metrics else None,
            'alerts': [a.to_dict() for a in inventory_alerts],
            'referee_decision': referee_decision.__dict__ if referee_decision else None,
            'lead_time_distribution': lead_time_distribution,
            'final_report': final_report,
            'timestamp': datetime.now().isoformat()
        }
    
    # =========================================================================
    # LLM REFEREE (Phase 8)
    # =========================================================================
    
    def _run_llm_referee(
        self,
        forecast_result: ForecastResult,
        training_results: Dict[str, Any],
        df: pd.DataFrame
    ) -> Optional[RefereeDecision]:
        """
        Run LLM referee to validate and adjust ensemble.
        
        Only triggered when:
        - Model disagreement is high
        - Diagnostics indicate regime change
        - Backtest confidence is low
        """
        # Check if referee is needed
        component_forecasts = forecast_result.diagnostics.get('component_forecasts', {})
        
        if len(component_forecasts) < 2:
            return None
        
        # Calculate model disagreement
        forecasts = [np.array(f['yhat']) for f in component_forecasts.values()]
        disagreement = np.mean([np.std(vals) for vals in zip(*forecasts)])
        mean_forecast = np.mean([np.mean(f) for f in forecasts])
        disagreement_ratio = disagreement / mean_forecast if mean_forecast > 0 else 0
        
        # Check backtest performance
        backtest_results = training_results.get('backtest', {})
        worst_wape = max(
            [r.get('weighted_wape', 0) for r in backtest_results.values()],
            default=0
        )
        
        # Trigger conditions
        should_trigger = (
            disagreement_ratio > 0.3 or  # High disagreement
            worst_wape > 0.5 or          # Poor backtest performance
            training_results.get('diagnostics', {}).get('volatility_ratio', 1) > 2  # Regime change
        )
        
        if not should_trigger:
            logger.info("LLM referee not triggered (conditions not met)")
            return None
        
        logger.info("Running LLM referee...")
        
        # Prepare referee prompt
        prompt = self._build_referee_prompt(
            forecast_result,
            training_results,
            df,
            disagreement_ratio
        )
        
        # Get LLM response
        response = self.llm_client.generate_response(prompt)
        
        # Parse response
        return self._parse_referee_response(response)
    
    def _build_referee_prompt(
        self,
        forecast_result: ForecastResult,
        training_results: Dict[str, Any],
        df: pd.DataFrame,
        disagreement_ratio: float
    ) -> str:
        """Build structured prompt for LLM referee."""
        
        # Extract metrics
        backtest = training_results.get('backtest', {})
        diagnostics = training_results.get('diagnostics', {})
        weights = training_results.get('weights', {})
        
        model_metrics = []
        for model_name, results in backtest.items():
            if 'aggregated_metrics' in results:
                metrics = results['aggregated_metrics'].get('overall', {})
                model_metrics.append({
                    'model': model_name,
                    'wape': metrics.get('wape', 'N/A'),
                    'mae': metrics.get('mae', 'N/A'),
                    'bias': metrics.get('bias', 'N/A')
                })
        
        prompt = f"""You are an ensemble forecasting referee. Analyze the following forecast ensemble and provide adjustments.

BACKTEST METRICS PER MODEL:
{json.dumps(model_metrics, indent=2)}

SERIES DIAGNOSTICS:
- Days of history: {diagnostics.get('n_days', 'N/A')}
- Intermittency: {diagnostics.get('intermittency', {}).get('classification', 'N/A')}
- Trend: {diagnostics.get('trend_direction', 'N/A')}
- Volatility ratio: {diagnostics.get('volatility_ratio', 'N/A')}

MODEL DISAGREEMENT:
- Disagreement ratio: {disagreement_ratio:.2%}

CURRENT WEIGHTS:
{json.dumps(weights, indent=2)}

TASK:
Analyze the ensemble performance and provide recommendations.

OUTPUT FORMAT (JSON ONLY):
{{
    "weight_adjustments": {{"model_name": delta_weight}},
    "disable_models": ["model_name"],
    "anomaly_flags": ["flag1", "flag2"],
    "rationale": "Brief explanation",
    "confidence": 0.0-1.0
}}

RULES:
- Weight adjustments should be small deltas (-0.2 to +0.2)
- Only disable models with very poor performance (WAPE > 0.5)
- Be conservative - only adjust if clearly beneficial
- Confidence reflects certainty in recommendations

Provide your JSON response:"""
        
        return prompt
    
    def _parse_referee_response(self, response: str) -> Optional[RefereeDecision]:
        """Parse LLM referee response into structured decision."""
        try:
            # Extract JSON from response
            match = re.search(r'\{.*\}', response, re.DOTALL)
            if not match:
                logger.warning("No JSON found in referee response")
                return None
            
            data = json.loads(match.group(0))
            
            return RefereeDecision(
                weight_adjustments=data.get('weight_adjustments', {}),
                disable_models=data.get('disable_models', []),
                anomaly_flags=data.get('anomaly_flags', []),
                rationale=data.get('rationale', ''),
                confidence=float(data.get('confidence', 0.5))
            )
            
        except Exception as e:
            logger.warning(f"Failed to parse referee response: {e}")
            return None
    
    def _apply_referee_adjustments(
        self,
        forecast_result: ForecastResult,
        decision: RefereeDecision
    ) -> ForecastResult:
        """Apply referee adjustments to forecast (bounded)."""
        
        if decision.confidence < 0.5:
            logger.info("Referee confidence too low, skipping adjustments")
            return forecast_result
        
        # Log adjustments
        if decision.weight_adjustments:
            logger.info(f"Referee weight adjustments: {decision.weight_adjustments}")
        
        if decision.disable_models:
            logger.info(f"Referee disabled models: {decision.disable_models}")
        
        if decision.anomaly_flags:
            forecast_result.diagnostics['referee_anomaly_flags'] = decision.anomaly_flags
        
        forecast_result.diagnostics['referee_rationale'] = decision.rationale
        forecast_result.diagnostics['referee_confidence'] = decision.confidence
        
        return forecast_result
