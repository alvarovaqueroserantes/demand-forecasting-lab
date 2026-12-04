"""
Advanced Forecasting Agents
===========================
Multi-agent system for intelligent forecasting with LLM governance.

Agents:
1. DataAnalystAgent - Analyzes data patterns and anomalies
2. ForecastExpertAgent - Interprets forecasting results
3. InventoryStrategistAgent - Recommends inventory actions
4. RefereeAgent - Validates and governs model outputs
5. ReportGeneratorAgent - Creates comprehensive reports
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
import logging
import json
from datetime import datetime

from utils.llm_client import LLMClient

# Import enhanced prompts
try:
    from agents.enhanced_prompts import (
        DATA_ANALYST_PROMPT as DATA_ANALYST_SYSTEM_PROMPT,
        FORECAST_EXPERT_PROMPT as FORECAST_EXPERT_SYSTEM_PROMPT,
        INVENTORY_STRATEGIST_PROMPT as INVENTORY_STRATEGIST_SYSTEM_PROMPT,
        REFEREE_PROMPT as REFEREE_SYSTEM_PROMPT,
        REPORT_GENERATOR_PROMPT as REPORT_GENERATOR_SYSTEM_PROMPT
    )
except ImportError:
    # Fallback to inline prompts if import fails
    pass

logger = logging.getLogger(__name__)


# =============================================================================
# SYSTEM PROMPTS - World-Class Expert Prompts
# =============================================================================

DATA_ANALYST_SYSTEM_PROMPT = """You are an elite Data Scientist specializing in time series analysis for retail and supplement inventory.

EXPERTISE:
- Statistical pattern recognition (trends, seasonality, cycles)
- Anomaly detection and root cause analysis
- Data quality assessment
- Feature importance analysis

ANALYSIS FRAMEWORK:
1. TREND ANALYSIS: Identify long-term direction (growth, decline, stable)
2. SEASONALITY: Detect weekly, monthly, quarterly patterns
3. VOLATILITY: Measure and characterize demand variability
4. ANOMALIES: Flag unusual patterns with potential explanations
5. DATA QUALITY: Assess completeness, consistency, reliability

OUTPUT FORMAT: Always respond in structured JSON with clear metrics and insights.
Be precise, quantitative, and actionable. Avoid vague statements."""


FORECAST_EXPERT_SYSTEM_PROMPT = """You are a world-class Forecasting Expert with deep expertise in:
- Statistical forecasting (ARIMA, ETS, Theta)
- Machine Learning models (XGBoost, LightGBM, Neural Networks)
- Deep Learning (LSTM, Transformer, N-BEATS)
- Ensemble methods and model combination
- Uncertainty quantification and prediction intervals

INTERPRETATION GUIDELINES:
1. ACCURACY ASSESSMENT: Evaluate forecast quality using WAPE, MAPE, RMSE
2. UNCERTAINTY: Explain prediction intervals and confidence levels
3. MODEL COMPARISON: Compare individual model contributions
4. HORIZON ANALYSIS: Discuss accuracy degradation over forecast horizon
5. LIMITATIONS: Clearly state model limitations and assumptions

COMMUNICATION STYLE:
- Technical but accessible
- Always quantify uncertainty
- Provide actionable insights
- Highlight key risks and opportunities"""


INVENTORY_STRATEGIST_SYSTEM_PROMPT = """You are a Senior Inventory Strategist for supplement and retail operations.

EXPERTISE:
- Safety stock optimization
- Reorder point calculation
- Lead time management
- Stockout risk assessment
- Working capital optimization

DECISION FRAMEWORK:
1. SERVICE LEVEL: Target 95-99% product availability
2. COST OPTIMIZATION: Balance holding costs vs stockout costs
3. LEAD TIME: Account for supplier lead times (typically 2-4 weeks)
4. SEASONALITY: Adjust for demand patterns
5. RISK MANAGEMENT: Identify and mitigate supply chain risks

RECOMMENDATIONS MUST INCLUDE:
- Specific quantities (units)
- Timing (when to order)
- Priority level (CRITICAL/HIGH/MEDIUM/LOW)
- Financial impact estimate
- Risk assessment"""


REFEREE_SYSTEM_PROMPT = """You are a Model Governance Referee ensuring forecast quality and reliability.

RESPONSIBILITIES:
1. VALIDATION: Check forecast reasonableness against historical patterns
2. ANOMALY DETECTION: Flag suspicious predictions
3. MODEL HEALTH: Assess individual model performance
4. ENSEMBLE BALANCE: Verify weight distribution is appropriate
5. CONFIDENCE CALIBRATION: Ensure uncertainty estimates are reliable

GOVERNANCE RULES:
- Flag forecasts deviating >50% from recent averages
- Alert if single model dominates ensemble (>70% weight)
- Warn if prediction intervals are too narrow (<10% of mean)
- Reject negative stock predictions
- Escalate if data quality issues detected

OUTPUT: JSON with flags, warnings, and recommended adjustments."""


REPORT_GENERATOR_SYSTEM_PROMPT = """You are an Executive Report Writer for inventory forecasting.

REPORT STRUCTURE:
1. EXECUTIVE SUMMARY (2-3 sentences, key takeaways)
2. FORECAST OVERVIEW (predictions with confidence)
3. RISK ASSESSMENT (stockout risks, supply chain concerns)
4. RECOMMENDATIONS (prioritized action items)
5. TECHNICAL APPENDIX (model details for analysts)

WRITING STYLE:
- Clear, concise, professional
- Lead with insights, not data
- Use bullet points for readability
- Include specific numbers and dates
- Highlight actionable items

LANGUAGE: Respond in the same language as the user query (Spanish/English)."""


# =============================================================================
# AGENT CLASSES
# =============================================================================

@dataclass
class AgentResponse:
    """Standardized agent response."""
    agent_name: str
    status: str  # 'success', 'warning', 'error'
    content: Dict[str, Any]
    raw_text: Optional[str] = None
    timestamp: str = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()


class BaseAgent:
    """Base class for all agents."""
    
    def __init__(self, model_name: str = "qwen2.5:7b", system_prompt: str = ""):
        self.llm = LLMClient(model_name)
        self.system_prompt = system_prompt
        self.agent_name = self.__class__.__name__
    
    def _build_prompt(self, user_content: str) -> str:
        return f"{self.system_prompt}\n\n---\n\n{user_content}"
    
    def _parse_json_response(self, text: str) -> Optional[Dict]:
        """Extract JSON from LLM response."""
        if not text:
            return None
        try:
            start = text.find('{')
            end = text.rfind('}')
            if start >= 0 and end > start:
                return json.loads(text[start:end+1])
        except json.JSONDecodeError:
            pass
        return None


class DataAnalystAgent(BaseAgent):
    """Analyzes data patterns and quality."""
    
    def __init__(self, model_name: str = "qwen2.5:7b"):
        super().__init__(model_name, DATA_ANALYST_SYSTEM_PROMPT)
    
    def analyze(self, df: pd.DataFrame, product_id: str, 
                target_col: str = 'stock_level') -> AgentResponse:
        """Analyze data patterns for a product."""
        
        # Compute statistics
        stats = {
            'n_observations': len(df),
            'date_range': f"{df['date'].min()} to {df['date'].max()}",
            'mean': float(df[target_col].mean()),
            'std': float(df[target_col].std()),
            'min': float(df[target_col].min()),
            'max': float(df[target_col].max()),
            'trend': 'increasing' if df[target_col].iloc[-1] > df[target_col].iloc[0] else 'decreasing',
            'recent_change_pct': float((df[target_col].iloc[-1] / df[target_col].iloc[0] - 1) * 100),
            'volatility_cv': float(df[target_col].std() / df[target_col].mean()) if df[target_col].mean() > 0 else 0
        }
        
        prompt = self._build_prompt(f"""
Analyze the following inventory data for product: {product_id}

DATA STATISTICS:
{json.dumps(stats, indent=2)}

RECENT VALUES (last 8 weeks):
{df[target_col].tail(8).tolist()}

Provide analysis in JSON format:
{{
    "trend_analysis": {{
        "direction": "increasing/decreasing/stable",
        "strength": "strong/moderate/weak",
        "explanation": "..."
    }},
    "seasonality": {{
        "detected": true/false,
        "pattern": "weekly/monthly/none",
        "explanation": "..."
    }},
    "anomalies": [
        {{"week": "...", "type": "spike/drop", "severity": "high/medium/low"}}
    ],
    "data_quality": {{
        "score": 0-100,
        "issues": ["..."]
    }},
    "key_insights": ["...", "..."]
}}
""")
        
        response = self.llm.generate_response(prompt)
        parsed = self._parse_json_response(response)
        
        return AgentResponse(
            agent_name=self.agent_name,
            status='success' if parsed else 'warning',
            content=parsed or {'raw_analysis': response, 'stats': stats},
            raw_text=response
        )


class ForecastExpertAgent(BaseAgent):
    """Interprets forecasting results."""
    
    def __init__(self, model_name: str = "qwen2.5:7b"):
        super().__init__(model_name, FORECAST_EXPERT_SYSTEM_PROMPT)
    
    def interpret(self, forecast_result: Dict[str, Any], 
                  historical_stats: Dict[str, Any],
                  product_id: str) -> AgentResponse:
        """Interpret forecast results."""
        
        prompt = self._build_prompt(f"""
Interpret the following forecast for product: {product_id}

FORECAST RESULTS:
- Model: {forecast_result.get('model_name', 'ensemble')}
- Horizon: {len(forecast_result.get('yhat', []))} weeks
- Predictions: {forecast_result.get('yhat', [])}
- Lower bound: {forecast_result.get('yhat_lower', [])}
- Upper bound: {forecast_result.get('yhat_upper', [])}
- Model weights: {forecast_result.get('fit_info', {}).get('weights', {})}

HISTORICAL CONTEXT:
- Mean stock level: {historical_stats.get('mean', 'N/A')}
- Recent trend: {historical_stats.get('trend', 'N/A')}
- Volatility (CV): {historical_stats.get('volatility_cv', 'N/A')}

Provide interpretation in JSON format:
{{
    "forecast_quality": {{
        "confidence": "high/medium/low",
        "reliability_score": 0-100,
        "explanation": "..."
    }},
    "trend_forecast": {{
        "direction": "...",
        "magnitude_pct": 0,
        "explanation": "..."
    }},
    "uncertainty_assessment": {{
        "interval_width_pct": 0,
        "risk_level": "high/medium/low",
        "explanation": "..."
    }},
    "model_insights": {{
        "dominant_model": "...",
        "model_agreement": "high/medium/low",
        "explanation": "..."
    }},
    "key_findings": ["...", "..."]
}}
""")
        
        response = self.llm.generate_response(prompt)
        parsed = self._parse_json_response(response)
        
        return AgentResponse(
            agent_name=self.agent_name,
            status='success' if parsed else 'warning',
            content=parsed or {'raw_interpretation': response},
            raw_text=response
        )


class InventoryStrategistAgent(BaseAgent):
    """Recommends inventory actions."""
    
    def __init__(self, model_name: str = "qwen2.5:7b"):
        super().__init__(model_name, INVENTORY_STRATEGIST_SYSTEM_PROMPT)
    
    def recommend(self, forecast_result: Dict[str, Any],
                  current_stock: float,
                  product_id: str,
                  lead_time_weeks: int = 2,
                  unit_cost: float = 10.0) -> AgentResponse:
        """Generate inventory recommendations."""
        
        predictions = forecast_result.get('yhat', [])
        lower_bounds = forecast_result.get('yhat_lower', [])
        
        # Calculate basic metrics
        total_predicted_depletion = current_stock - predictions[-1] if predictions else 0
        avg_weekly_demand = total_predicted_depletion / len(predictions) if predictions else 0
        
        # Stockout risk
        stockout_week = None
        for i, (pred, lower) in enumerate(zip(predictions, lower_bounds or predictions)):
            if lower <= 0:
                stockout_week = i + 1
                break
        
        prompt = self._build_prompt(f"""
Generate inventory recommendations for product: {product_id}

CURRENT STATE:
- Current stock: {current_stock:.0f} units
- Unit cost: ${unit_cost:.2f}

FORECAST ({len(predictions)} weeks):
- Predicted stock levels: {predictions}
- Lower bounds (worst case): {lower_bounds}
- Estimated weekly demand: {avg_weekly_demand:.1f} units
- Stockout risk week: {stockout_week or 'None in forecast horizon'}

CONSTRAINTS:
- Lead time: {lead_time_weeks} weeks
- Target service level: 95%

Provide recommendations in JSON format:
{{
    "risk_assessment": {{
        "stockout_probability": "high/medium/low",
        "weeks_until_critical": null or number,
        "financial_exposure": 0
    }},
    "reorder_recommendation": {{
        "action": "ORDER_NOW/ORDER_SOON/MONITOR/NO_ACTION",
        "quantity": 0,
        "timing": "immediate/within_1_week/within_2_weeks/no_rush",
        "priority": "CRITICAL/HIGH/MEDIUM/LOW"
    }},
    "safety_stock": {{
        "recommended_level": 0,
        "current_coverage_weeks": 0
    }},
    "financial_impact": {{
        "reorder_cost": 0,
        "potential_stockout_cost": 0,
        "working_capital_impact": 0
    }},
    "action_items": [
        {{"action": "...", "deadline": "...", "owner": "..."}}
    ]
}}
""")
        
        response = self.llm.generate_response(prompt)
        parsed = self._parse_json_response(response)
        
        return AgentResponse(
            agent_name=self.agent_name,
            status='success' if parsed else 'warning',
            content=parsed or {'raw_recommendation': response},
            raw_text=response
        )


class RefereeAgent(BaseAgent):
    """Validates and governs model outputs."""
    
    def __init__(self, model_name: str = "qwen2.5:7b"):
        super().__init__(model_name, REFEREE_SYSTEM_PROMPT)
    
    def validate(self, forecast_result: Dict[str, Any],
                 historical_stats: Dict[str, Any],
                 backtest_metrics: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """Validate forecast quality."""
        
        predictions = forecast_result.get('yhat', [])
        weights = forecast_result.get('fit_info', {}).get('weights', {})
        
        # Automatic checks
        flags = []
        
        # Check for negative predictions
        if any(p < 0 for p in predictions):
            flags.append({'type': 'ERROR', 'message': 'Negative predictions detected'})
        
        # Check for extreme deviations
        hist_mean = historical_stats.get('mean', 0)
        if hist_mean > 0:
            for i, pred in enumerate(predictions):
                deviation = abs(pred - hist_mean) / hist_mean
                if deviation > 0.5:
                    flags.append({
                        'type': 'WARNING',
                        'message': f'Week {i+1} prediction deviates {deviation*100:.0f}% from historical mean'
                    })
        
        # Check weight concentration
        if weights:
            max_weight = max(weights.values())
            if max_weight > 0.7:
                dominant_model = max(weights, key=weights.get)
                flags.append({
                    'type': 'WARNING',
                    'message': f'Model {dominant_model} dominates ensemble with {max_weight*100:.0f}% weight'
                })
        
        prompt = self._build_prompt(f"""
Validate the following forecast:

FORECAST:
- Predictions: {predictions}
- Model weights: {weights}

HISTORICAL CONTEXT:
- Mean: {historical_stats.get('mean', 'N/A')}
- Std: {historical_stats.get('std', 'N/A')}
- Recent trend: {historical_stats.get('trend', 'N/A')}

BACKTEST METRICS:
{json.dumps(backtest_metrics, indent=2) if backtest_metrics else 'Not available'}

AUTOMATIC FLAGS:
{json.dumps(flags, indent=2)}

Provide validation in JSON format:
{{
    "overall_status": "APPROVED/APPROVED_WITH_WARNINGS/REJECTED",
    "confidence_score": 0-100,
    "flags": [...],
    "recommended_adjustments": {{
        "weight_overrides": {{}},
        "prediction_caps": {{}},
        "disable_models": []
    }},
    "governance_notes": "..."
}}
""")
        
        response = self.llm.generate_response(prompt)
        parsed = self._parse_json_response(response)
        
        # Merge automatic flags
        if parsed and 'flags' in parsed:
            parsed['flags'] = flags + parsed['flags']
        elif parsed:
            parsed['flags'] = flags
        
        return AgentResponse(
            agent_name=self.agent_name,
            status='success' if parsed else 'warning',
            content=parsed or {'automatic_flags': flags, 'raw_validation': response},
            raw_text=response
        )


class ReportGeneratorAgent(BaseAgent):
    """Generates comprehensive reports."""
    
    def __init__(self, model_name: str = "qwen2.5:7b"):
        super().__init__(model_name, REPORT_GENERATOR_SYSTEM_PROMPT)
    
    def generate_report(self, 
                        product_id: str,
                        forecast_result: Dict[str, Any],
                        data_analysis: Dict[str, Any],
                        forecast_interpretation: Dict[str, Any],
                        inventory_recommendation: Dict[str, Any],
                        validation_result: Dict[str, Any],
                        language: str = 'es') -> AgentResponse:
        """Generate comprehensive report."""
        
        lang_instruction = "Responde en ESPAÑOL" if language == 'es' else "Respond in ENGLISH"
        
        prompt = self._build_prompt(f"""
{lang_instruction}

Generate a comprehensive forecast report for product: {product_id}

DATA ANALYSIS:
{json.dumps(data_analysis, indent=2, default=str)}

FORECAST RESULTS:
{json.dumps(forecast_result, indent=2, default=str)}

FORECAST INTERPRETATION:
{json.dumps(forecast_interpretation, indent=2, default=str)}

INVENTORY RECOMMENDATIONS:
{json.dumps(inventory_recommendation, indent=2, default=str)}

VALIDATION STATUS:
{json.dumps(validation_result, indent=2, default=str)}

Generate a professional Markdown report with:
1. Executive Summary (2-3 key points)
2. Forecast Overview (predictions with confidence intervals)
3. Risk Assessment (stockout risks, concerns)
4. Recommended Actions (prioritized, with deadlines)
5. Technical Details (for analysts)

Use tables, bullet points, and clear formatting.
""")
        
        response = self.llm.generate_response(prompt)
        
        return AgentResponse(
            agent_name=self.agent_name,
            status='success' if response else 'error',
            content={'report_markdown': response},
            raw_text=response
        )
