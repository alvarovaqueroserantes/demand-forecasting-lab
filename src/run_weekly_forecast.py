#!/usr/bin/env python3
"""
Weekly Stock Forecasting Pipeline
==================================
Main script to run the complete forecasting pipeline on weekly stock data.

Usage:
    python run_weekly_forecast.py --data datasets/Test_forecasting\ -\ Hoja\ 1.csv
    python run_weekly_forecast.py --data datasets/Test_forecasting\ -\ Hoja\ 1.csv --product alpha_lipoic_acid
    python run_weekly_forecast.py --data datasets/Test_forecasting\ -\ Hoja\ 1.csv --all --no-agents
"""

import argparse
import logging
import sys
import os
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agents.master_orchestrator import MasterOrchestrator, run_full_pipeline
from preprocessing.weekly_adapter import load_weekly_stock_data, get_product_summary

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Weekly Stock Forecasting Pipeline')
    parser.add_argument('--data', type=str, required=True, help='Path to data file')
    parser.add_argument('--product', type=str, default=None, help='Product ID to forecast (default: first product)')
    parser.add_argument('--all', action='store_true', help='Forecast all products')
    parser.add_argument('--horizon', type=int, default=6, help='Forecast horizon in weeks (1-6)')
    parser.add_argument('--model', type=str, default='qwen2.5:7b', help='Ollama model name')
    parser.add_argument('--no-agents', action='store_true', help='Skip LLM agent analysis')
    parser.add_argument('--output', type=str, default='results', help='Output directory')
    parser.add_argument('--language', type=str, default='es', choices=['es', 'en'], help='Report language')
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.data):
        logger.error(f"Data file not found: {args.data}")
        sys.exit(1)
    
    if args.horizon < 1 or args.horizon > 6:
        logger.error("Horizon must be between 1 and 6 weeks")
        sys.exit(1)
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    logger.info("=" * 60)
    logger.info("WEEKLY STOCK FORECASTING PIPELINE")
    logger.info("=" * 60)
    logger.info(f"Data: {args.data}")
    logger.info(f"Horizon: {args.horizon} weeks")
    logger.info(f"Model: {args.model}")
    logger.info(f"Run agents: {not args.no_agents}")
    logger.info("=" * 60)
    
    # Initialize orchestrator
    orchestrator = MasterOrchestrator(model_name=args.model)
    
    # Load data
    logger.info("Loading data...")
    load_result = orchestrator.load_data(args.data, data_type='weekly_stock')
    
    if load_result['status'] != 'success':
        logger.error(f"Data loading failed: {load_result.get('error')}")
        sys.exit(1)
    
    logger.info(f"Loaded {load_result['n_products']} products, {load_result['n_rows']} data points")
    logger.info(f"Date range: {load_result['date_range']}")
    
    # Show product summary
    products = orchestrator.get_product_list()
    logger.info("\nProduct Summary:")
    for p in products[:5]:  # Show first 5
        logger.info(f"  - {p['product_id']}: {p['product_name']} (current: {p['current_stock']:.0f}, risk: {p['risk_level']})")
    if len(products) > 5:
        logger.info(f"  ... and {len(products) - 5} more products")
    
    # Fit models
    logger.info("\nFitting forecasting models...")
    fit_result = orchestrator.fit_models()
    
    if fit_result['status'] != 'success':
        logger.error(f"Model fitting failed: {fit_result.get('error')}")
        sys.exit(1)
    
    logger.info(f"Models fitted for {fit_result['products_fitted']} products")
    
    # Generate forecasts
    if args.all:
        logger.info("\nGenerating forecasts for all products...")
        results = orchestrator.forecast_all_products(
            horizon_weeks=args.horizon,
            run_agents=not args.no_agents
        )
        
        # Save risk dashboard
        risk_df = orchestrator.get_risk_dashboard(args.horizon)
        risk_path = os.path.join(args.output, 'risk_dashboard.csv')
        risk_df.to_csv(risk_path, index=False)
        logger.info(f"Risk dashboard saved to {risk_path}")
        
        # Save summary report
        report_path = os.path.join(args.output, 'forecast_summary.md')
        with open(report_path, 'w') as f:
            f.write(f"# Weekly Stock Forecast Summary\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
            f.write(f"## Risk Overview\n\n")
            
            for _, row in risk_df.iterrows():
                f.write(f"### {row['product_id']}\n")
                f.write(f"- Current Stock: {row['current_stock']:.0f}\n")
                f.write(f"- Week 1 Forecast: {row['forecast_week_1']:.0f}\n")
                f.write(f"- Week 6 Forecast: {row['forecast_week_6']:.0f}\n")
                f.write(f"- Risk Level: **{row['risk_level']}**\n\n")
        
        logger.info(f"Summary report saved to {report_path}")
        
    else:
        # Single product forecast
        product_id = args.product
        if product_id is None:
            # Use first product
            product_id = products[0]['product_id']
        
        logger.info(f"\nGenerating forecast for {product_id}...")
        result = orchestrator.forecast_product(
            product_id,
            horizon_weeks=args.horizon,
            run_agents=not args.no_agents,
            language=args.language
        )
        
        if result['status'] != 'success':
            logger.error(f"Forecast failed: {result.get('error')}")
            sys.exit(1)
        
        # Display results
        forecast = result.get('forecast', {})
        logger.info("\nForecast Results:")
        logger.info(f"  Model: {forecast.get('model_name')}")
        logger.info(f"  Dates: {forecast.get('dates')}")
        logger.info(f"  Predictions: {[f'{v:.0f}' for v in forecast.get('yhat', [])]}")
        
        if forecast.get('fit_info', {}).get('weights'):
            logger.info(f"  Weights: {forecast['fit_info']['weights']}")
        
        # Save report
        if 'final_report' in result and result['final_report']:
            report_path = os.path.join(args.output, f'forecast_{product_id}.md')
            with open(report_path, 'w') as f:
                f.write(result['final_report'])
            logger.info(f"\nReport saved to {report_path}")
        
        # Save forecast data
        import pandas as pd
        forecast_df = pd.DataFrame({
            'date': forecast.get('dates', []),
            'forecast': forecast.get('yhat', []),
            'lower_bound': forecast.get('yhat_lower', []),
            'upper_bound': forecast.get('yhat_upper', [])
        })
        csv_path = os.path.join(args.output, f'forecast_{product_id}.csv')
        forecast_df.to_csv(csv_path, index=False)
        logger.info(f"Forecast data saved to {csv_path}")
    
    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
