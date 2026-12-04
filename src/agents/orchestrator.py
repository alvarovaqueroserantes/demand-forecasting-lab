import pandas as pd
import logging
from typing import Dict, Any, List
from forecasting.lstm_engine import LSTMEngine
from agents.inventory_agent import InventoryAgent
from utils.llm_client import LLMClient
import re

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OrchestratorAgent:
    def __init__(self, model_name: str = "qwen2.5:7b"):
        self.llm_client = LLMClient(model_name)
        self.lstm_engine = LSTMEngine()
        self.inventory_agent = InventoryAgent(model_name=model_name)
        
    def process_query(self, user_query: str, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Main entry point for processing a natural language forecasting query.
        
        Args:
            user_query: The user's natural language request.
            df: The full dataset.
            
        Returns:
            Dict containing the final report and structured data.
        """
        logger.info(f"Orchestrator received query: {user_query}")
        
        # 1. Parse Query
        query_params = self._parse_query(user_query, df)
        product_id = query_params.get('product_id')
        horizon = query_params.get('horizon', 30)
        
        if not product_id:
            return {
                "error": "Could not identify a valid product ID from the query.",
                "report": "I'm sorry, I couldn't understand which product you want to forecast. Please specify a valid Product ID."
            }
            
        logger.info(f"Target Product: {product_id}, Horizon: {horizon} days")
        
        # Filter data for the specific product
        product_df = df[df['product_id'] == product_id].copy()
        
        if product_df.empty:
             return {
                "error": f"No data found for product {product_id}",
                "report": f"I found no historical data for product {product_id}."
            }
            
        # Aggregate to daily level if needed
        if 'date' in product_df.columns:
            product_df['date'] = pd.to_datetime(product_df['date'])
            daily_df = product_df.groupby('date')['units_sold'].sum().reset_index()
        else:
            daily_df = product_df
            
        # 2. Run LSTM Forecast
        logger.info("Running LSTM Engine...")
        self.lstm_engine.train(daily_df)
        lstm_results = self.lstm_engine.predict_recursive(daily_df, periods=horizon)
        
        # 3. Run LLM Expert Analysis
        # We pass the LSTM results to the agent so it can incorporate them into its analysis
        logger.info("Running LLM Expert Analysis...")
        llm_analysis = self.inventory_agent.analyze_and_forecast(
            product_id=product_id,
            store_id=product_df['store_id'].iloc[0] if 'store_id' in product_df.columns else 'Unknown',
            historical_data=daily_df,
            forecast_periods=horizon,
            lstm_forecast=lstm_results # Passing LSTM results for context
        )
        
        # 4. Synthesize Final Report
        logger.info("Synthesizing Final Report...")
        final_report = self._synthesize_report(user_query, lstm_results, llm_analysis)
        
        return {
            "product_id": product_id,
            "horizon": horizon,
            "lstm_forecast": lstm_results,
            "llm_analysis": llm_analysis,
            "final_report": final_report
        }

    def _parse_query(self, query: str, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Uses LLM to extract product ID and forecast horizon from the query.
        """
        # Get list of valid product IDs to help the LLM
        valid_products = df['product_id'].unique().tolist()[:50] # Limit to 50 to avoid token overflow
        
        prompt = f"""
        Extract the 'product_id' and 'horizon' (number of days) from the following user query.
        
        User Query: "{query}"
        
        Valid Product IDs (examples): {valid_products}
        
        Return ONLY a JSON object with keys 'product_id' and 'horizon'.
        If horizon is not specified, default to 30.
        If product_id is not found, try to match the closest valid ID or return null.
        """
        
        response = self.llm_client.generate_response(prompt)
        
        try:
            # simple parsing, assuming LLM returns valid JSON or close to it
            # In a real prod env, we'd use a more robust parser
            import json
            # Find JSON block
            match = re.search(r'\{.*\}', response, re.DOTALL)
            if match:
                json_str = match.group(0)
                return json.loads(json_str)
            else:
                return {"horizon": 30} # Fallback
        except Exception as e:
            logger.error(f"Error parsing query: {e}")
            return {"horizon": 30}

    def _synthesize_report(self, query: str, lstm_results: Dict, llm_analysis: Dict) -> str:
        """
        Synthesizes the final report using the LLM.
        """
        lstm_summary = f"""
        LSTM Recursive Forecast (Next {len(lstm_results['forecast_values'])} days):
        - First 5 days: {lstm_results['forecast_values'][:5]}
        - Total Predicted Volume: {sum(lstm_results['forecast_values']):.2f}
        - Trend: {'Increasing' if lstm_results['forecast_values'][-1] > lstm_results['forecast_values'][0] else 'Decreasing'}
        """
        
        prompt = f"""
        You are the Chief Forecasting Orchestrator.
        
        User Query: "{query}"
        
        We have two expert inputs:
        
        1. LSTM MODEL (Quantitative/Recursive):
        {lstm_summary}
        
        2. LLM MARKET EXPERT (Qualitative/Reasoning):
        {llm_analysis['analysis']}
        
        YOUR TASK:
        Create a FINAL ANALYSIS REPORT in SPANISH that combines these insights.
        - Acknowledge the LSTM's specific numerical predictions.
        - Integrate the LLM Expert's reasoning about trends and risks.
        - Provide a unified conclusion.
        - Format it beautifully with Markdown.
        
        Structure:
        # Final Analysis Report
        ## Executive Summary
        ## Detailed Forecast (Ensemble View)
        ## Risk Assessment
        ## Recommended Actions
        """
        
        return self.llm_client.generate_response(prompt)
