"""
Master Orchestrator
===================
Coordinates all forecasting agents and models for end-to-end predictions.

Pipeline:
1. Data Loading & Transformation
2. Data Analysis (DataAnalystAgent)
3. Model Training & Forecasting
4. Forecast Interpretation (ForecastExpertAgent)
5. Inventory Strategy (InventoryStrategistAgent)
6. Validation (RefereeAgent)
7. Report Generation (ReportGeneratorAgent)
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List
from datetime import datetime
import logging
import traceback

from preprocessing.weekly_adapter import (
    load_weekly_stock_data, 
    prepare_for_forecasting,
    get_product_summary
)
from forecasting.weekly_forecaster import WeeklyForecaster, MultiProductForecaster, WeeklyForecastConfig
from agents.forecasting_agents import (
    DataAnalystAgent,
    ForecastExpertAgent,
    InventoryStrategistAgent,
    RefereeAgent,
    ReportGeneratorAgent,
    AgentResponse
)

logger = logging.getLogger(__name__)


class MasterOrchestrator:
    """
    Master orchestrator for the forecasting platform.
    
    Coordinates:
    - Data transformation
    - Multi-model forecasting
    - Multi-agent analysis
    - Report generation
    """
    
    def __init__(self, model_name: str = "qwen2.5:7b"):
        self.model_name = model_name
        
        # Initialize agents
        self.data_analyst = DataAnalystAgent(model_name)
        self.forecast_expert = ForecastExpertAgent(model_name)
        self.inventory_strategist = InventoryStrategistAgent(model_name)
        self.referee = RefereeAgent(model_name)
        self.report_generator = ReportGeneratorAgent(model_name)
        
        # Forecaster (initialized on fit)
        self.forecaster: Optional[MultiProductForecaster] = None
        self.data: Optional[pd.DataFrame] = None
        self.product_summary: Optional[pd.DataFrame] = None
        
        logger.info(f"MasterOrchestrator initialized with model: {model_name}")
    
    def load_data(self, filepath: str, data_type: str = 'weekly_stock') -> Dict[str, Any]:
        """
        Load and transform data.
        
        Args:
            filepath: Path to data file
            data_type: 'weekly_stock' for wide format, 'standard' for long format
            
        Returns:
            Loading summary
        """
        logger.info(f"Loading data from {filepath} (type: {data_type})")
        
        try:
            if data_type == 'weekly_stock':
                self.data = load_weekly_stock_data(filepath)
                self.data = prepare_for_forecasting(self.data, target_col='stock_level')
            else:
                # Standard format
                self.data = pd.read_csv(filepath)
                self.data.columns = [c.strip().lower().replace(' ', '_') for c in self.data.columns]
                if 'date' in self.data.columns:
                    self.data['date'] = pd.to_datetime(self.data['date'])
            
            self.product_summary = get_product_summary(self.data)
            
            return {
                'status': 'success',
                'n_rows': len(self.data),
                'n_products': self.data['product_id'].nunique(),
                'date_range': f"{self.data['date'].min()} to {self.data['date'].max()}",
                'products': self.data['product_id'].unique().tolist()
            }
        except Exception as e:
            logger.error(f"Data loading failed: {e}")
            return {'status': 'error', 'error': str(e)}
    
    def fit_models(self, config: Optional[WeeklyForecastConfig] = None) -> Dict[str, Any]:
        """
        Fit forecasting models for all products.
        """
        if self.data is None:
            return {'status': 'error', 'error': 'No data loaded. Call load_data() first.'}
        
        logger.info("Fitting forecasting models...")
        
        config = config or WeeklyForecastConfig()
        self.forecaster = MultiProductForecaster(config)
        
        results = self.forecaster.fit_all(
            self.data,
            product_col='product_id',
            target_col='stock_level',
            date_col='date'
        )
        
        return {
            'status': 'success',
            'products_fitted': len(self.forecaster.product_forecasters),
            'details': results
        }
    
    def forecast_product(self, 
                         product_id: str,
                         horizon_weeks: int = 6,
                         run_agents: bool = True,
                         language: str = 'es') -> Dict[str, Any]:
        """
        Generate complete forecast for a product.
        
        Args:
            product_id: Product identifier
            horizon_weeks: Forecast horizon (1-6 weeks)
            run_agents: Whether to run LLM agents for analysis
            language: Report language ('es' or 'en')
            
        Returns:
            Complete forecast result with analysis and recommendations
        """
        if self.forecaster is None:
            return {'status': 'error', 'error': 'Models not fitted. Call fit_models() first.'}
        
        if product_id not in self.forecaster.product_forecasters:
            return {'status': 'error', 'error': f'Product {product_id} not found'}
        
        logger.info(f"Generating forecast for {product_id} ({horizon_weeks} weeks)")
        
        result = {
            'status': 'success',
            'product_id': product_id,
            'horizon_weeks': horizon_weeks,
            'timestamp': datetime.now().isoformat()
        }
        
        try:
            # Get product data
            product_df = self.data[self.data['product_id'] == product_id].copy()
            current_stock = product_df['stock_level'].iloc[-1]
            
            # Historical statistics
            historical_stats = {
                'mean': float(product_df['stock_level'].mean()),
                'std': float(product_df['stock_level'].std()),
                'min': float(product_df['stock_level'].min()),
                'max': float(product_df['stock_level'].max()),
                'current': float(current_stock),
                'trend': 'decreasing' if product_df['stock_level'].iloc[-1] < product_df['stock_level'].iloc[0] else 'increasing',
                'volatility_cv': float(product_df['stock_level'].std() / product_df['stock_level'].mean())
            }
            result['historical_stats'] = historical_stats
            
            # Generate forecast
            forecast_result = self.forecaster.predict_product(
                product_id, 
                periods=horizon_weeks,
                target_col='stock_level',
                date_col='date'
            )
            
            if forecast_result is None:
                return {'status': 'error', 'error': 'Forecast generation failed'}
            
            result['forecast'] = {
                'model_name': forecast_result.model_name,
                'dates': forecast_result.dates,
                'yhat': forecast_result.yhat,
                'yhat_lower': forecast_result.yhat_lower,
                'yhat_upper': forecast_result.yhat_upper,
                'fit_info': forecast_result.fit_info
            }
            
            # Run agents if requested
            if run_agents:
                result['agents'] = {}
                
                # 1. Data Analysis
                logger.info("Running DataAnalystAgent...")
                data_analysis = self.data_analyst.analyze(product_df, product_id)
                result['agents']['data_analysis'] = data_analysis.content
                
                # 2. Forecast Interpretation
                logger.info("Running ForecastExpertAgent...")
                forecast_interpretation = self.forecast_expert.interpret(
                    result['forecast'],
                    historical_stats,
                    product_id
                )
                result['agents']['forecast_interpretation'] = forecast_interpretation.content
                
                # 3. Inventory Strategy
                logger.info("Running InventoryStrategistAgent...")
                inventory_recommendation = self.inventory_strategist.recommend(
                    result['forecast'],
                    current_stock,
                    product_id
                )
                result['agents']['inventory_recommendation'] = inventory_recommendation.content
                
                # 4. Validation
                logger.info("Running RefereeAgent...")
                validation = self.referee.validate(
                    result['forecast'],
                    historical_stats
                )
                result['agents']['validation'] = validation.content
                
                # 5. Report Generation
                logger.info("Running ReportGeneratorAgent...")
                report = self.report_generator.generate_report(
                    product_id,
                    result['forecast'],
                    data_analysis.content,
                    forecast_interpretation.content,
                    inventory_recommendation.content,
                    validation.content,
                    language=language
                )
                result['final_report'] = report.content.get('report_markdown', '')
            
            return result
            
        except Exception as e:
            logger.error(f"Forecast failed: {e}\n{traceback.format_exc()}")
            return {'status': 'error', 'error': str(e)}
    
    def forecast_all_products(self, 
                              horizon_weeks: int = 6,
                              run_agents: bool = False) -> Dict[str, Any]:
        """
        Generate forecasts for all products.
        
        Args:
            horizon_weeks: Forecast horizon
            run_agents: Whether to run LLM agents (slower)
            
        Returns:
            Forecasts for all products
        """
        if self.forecaster is None:
            return {'status': 'error', 'error': 'Models not fitted'}
        
        results = {}
        products = list(self.forecaster.product_forecasters.keys())
        
        for product_id in products:
            logger.info(f"Forecasting {product_id}...")
            results[product_id] = self.forecast_product(
                product_id, 
                horizon_weeks, 
                run_agents=run_agents
            )
        
        return {
            'status': 'success',
            'n_products': len(results),
            'forecasts': results
        }
    
    def get_risk_dashboard(self, horizon_weeks: int = 6) -> pd.DataFrame:
        """
        Generate risk dashboard for all products.
        """
        if self.forecaster is None:
            return pd.DataFrame()
        
        return self.forecaster.get_stockout_risk_report(periods=horizon_weeks)
    
    def get_product_list(self) -> List[Dict[str, Any]]:
        """
        Get list of products with summary info.
        """
        if self.product_summary is None:
            return []
        
        return self.product_summary.to_dict('records')
    
    def quick_forecast(self, product_id: str, horizon_weeks: int = 6) -> Dict[str, Any]:
        """
        Quick forecast without LLM agents (faster).
        """
        return self.forecast_product(product_id, horizon_weeks, run_agents=False)


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def run_full_pipeline(
    data_path: str,
    product_id: Optional[str] = None,
    horizon_weeks: int = 6,
    model_name: str = "qwen2.5:7b",
    language: str = 'es'
) -> Dict[str, Any]:
    """
    Run the complete forecasting pipeline.
    
    Args:
        data_path: Path to data file
        product_id: Specific product to forecast (None for all)
        horizon_weeks: Forecast horizon
        model_name: Ollama model name
        language: Report language
        
    Returns:
        Complete pipeline results
    """
    orchestrator = MasterOrchestrator(model_name)
    
    # Load data
    load_result = orchestrator.load_data(data_path, data_type='weekly_stock')
    if load_result['status'] != 'success':
        return load_result
    
    # Fit models
    fit_result = orchestrator.fit_models()
    if fit_result['status'] != 'success':
        return fit_result
    
    # Generate forecasts
    if product_id:
        return orchestrator.forecast_product(product_id, horizon_weeks, run_agents=True, language=language)
    else:
        return orchestrator.forecast_all_products(horizon_weeks, run_agents=False)
