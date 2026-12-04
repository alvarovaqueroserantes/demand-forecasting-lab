"""
Weekly Stock Forecasting Page
=============================
Streamlit page for weekly stock level forecasting.
Supports the new wide-format dataset (products × weeks).
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime
import traceback

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from streamlit_echarts import st_echarts


def show():
    st.title("📊 Weekly Stock Forecaster")
    st.markdown("### AI-Powered Stock Level Predictions (1-6 Weeks)")
    
    # Header info card
    st.markdown("""
    <div style="border: 1px solid #C9B8A8; border-radius: 2px; padding: 1.5rem; 
                background: linear-gradient(135deg, #FFFFFF 0%, #F5F5DC 100%); margin-bottom: 2rem;">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <div>
                <h4 style="color: #5D4E37; font-weight: 300; margin: 0 0 0.5rem 0;">
                    Hybrid Ensemble Forecasting
                </h4>
                <p style="color: #8B7355; font-size: 0.85rem; margin: 0; line-height: 1.6;">
                    Combines Prophet, LSTM, Gradient Boosting, and statistical models with 
                    learned weights and conformal uncertainty intervals.
                </p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Data source selection
    st.markdown("#### Data Source")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        data_source = st.radio(
            "Select data source",
            ["Weekly Stock Data (Test_forecasting)", "Upload Custom File"],
            horizontal=True,
            label_visibility="collapsed"
        )
    
    # Load data based on selection
    df = None
    
    if data_source == "Weekly Stock Data (Test_forecasting)":
        data_path = os.path.join(
            os.path.dirname(__file__), '..', '..', 
            'datasets', 'Test_forecasting - Hoja 1.csv'
        )
        
        if os.path.exists(data_path):
            try:
                from preprocessing.weekly_adapter import load_weekly_stock_data, prepare_for_forecasting, get_product_summary
                
                with st.spinner("Loading and transforming data..."):
                    df = load_weekly_stock_data(data_path)
                    df = prepare_for_forecasting(df, target_col='stock_level')
                    product_summary = get_product_summary(df)
                
                st.success(f"✓ Loaded {df['product_id'].nunique()} products, {len(df)} data points")
                
                # Show product summary
                with st.expander("📋 Product Summary"):
                    st.dataframe(product_summary, use_container_width=True)
                    
            except Exception as e:
                st.error(f"Error loading data: {e}")
                st.code(traceback.format_exc())
                return
        else:
            st.error(f"Data file not found: {data_path}")
            return
    else:
        uploaded_file = st.file_uploader(
            "Upload CSV file (wide format: products × weeks)",
            type=['csv']
        )
        if uploaded_file:
            try:
                from preprocessing.weekly_adapter import load_weekly_stock_data, prepare_for_forecasting
                
                # Save temporarily
                temp_path = "/tmp/uploaded_forecast_data.csv"
                with open(temp_path, 'wb') as f:
                    f.write(uploaded_file.getvalue())
                
                df = load_weekly_stock_data(temp_path)
                df = prepare_for_forecasting(df, target_col='stock_level')
                
                st.success(f"✓ Loaded {df['product_id'].nunique()} products")
            except Exception as e:
                st.error(f"Error processing file: {e}")
                return
    
    if df is None:
        st.info("Please select or upload a data source to continue.")
        return
    
    st.markdown("---")
    
    # Forecast configuration
    st.markdown("#### Forecast Configuration")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        products = sorted(df['product_id'].unique().tolist())
        product_names = df.groupby('product_id')['product_name'].first().to_dict()
        
        # Create display names
        product_options = [f"{pid} ({product_names.get(pid, '')})" for pid in products]
        selected_idx = st.selectbox(
            "Select Product",
            range(len(products)),
            format_func=lambda x: product_options[x]
        )
        selected_product = products[selected_idx]
    
    with col2:
        horizon_options = {
            "1 Week": 1,
            "2 Weeks": 2,
            "3 Weeks": 3,
            "4 Weeks": 4,
            "5 Weeks": 5,
            "6 Weeks": 6
        }
        selected_horizon = st.selectbox(
            "Forecast Horizon",
            list(horizon_options.keys()),
            index=5  # Default to 6 weeks
        )
        horizon_weeks = horizon_options[selected_horizon]
    
    with col3:
        run_agents = st.checkbox(
            "Run AI Analysis",
            value=True,
            help="Enable LLM-powered analysis and recommendations (slower but more insightful)"
        )
    
    # Model info
    st.markdown("""
    <div style="display: flex; gap: 2rem; margin: 1rem 0;">
        <div style="display: flex; align-items: center; gap: 0.5rem;">
            <div style="width: 8px; height: 8px; background-color: #5D4E37; border-radius: 50%;"></div>
            <span style="color: #5D4E37; font-size: 0.85rem;">MODELS: Prophet + LSTM + GBM + Naive</span>
        </div>
        <div style="display: flex; align-items: center; gap: 0.5rem;">
            <div style="width: 8px; height: 8px; background-color: #8B7355; border-radius: 50%;"></div>
            <span style="color: #5D4E37; font-size: 0.85rem;">UNCERTAINTY: Ensemble + Conformal</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Generate forecast button
    if st.button("🚀 Generate Forecast", type="primary", use_container_width=True):
        with st.spinner("Training models and generating forecast..."):
            try:
                from agents.master_orchestrator import MasterOrchestrator
                
                # Initialize orchestrator
                orchestrator = MasterOrchestrator(model_name="qwen2.5:7b")
                
                # Set data directly (already loaded)
                orchestrator.data = df
                from preprocessing.weekly_adapter import get_product_summary
                orchestrator.product_summary = get_product_summary(df)
                
                # Fit models
                st.info("Training forecasting models...")
                fit_result = orchestrator.fit_models()
                
                if fit_result['status'] != 'success':
                    st.error(f"Model training failed: {fit_result.get('error', 'Unknown error')}")
                    return
                
                st.info(f"Models trained for {fit_result['products_fitted']} products")
                
                # Generate forecast
                st.info(f"Generating {horizon_weeks}-week forecast for {selected_product}...")
                result = orchestrator.forecast_product(
                    selected_product,
                    horizon_weeks=horizon_weeks,
                    run_agents=run_agents,
                    language='es'
                )
                
                if result['status'] != 'success':
                    st.error(f"Forecast failed: {result.get('error', 'Unknown error')}")
                    return
                
                st.success("✓ Forecast generated successfully!")
                
                # Store in session state
                st.session_state['last_forecast'] = result
                st.session_state['last_product'] = selected_product
                
            except Exception as e:
                st.error(f"Error: {e}")
                st.code(traceback.format_exc())
                return
    
    # Display results if available
    if 'last_forecast' in st.session_state and st.session_state.get('last_product') == selected_product:
        result = st.session_state['last_forecast']
        
        st.markdown("---")
        
        # Forecast visualization
        st.markdown("### 📈 Forecast Results")
        
        forecast = result.get('forecast', {})
        historical_stats = result.get('historical_stats', {})
        
        # Get historical data for visualization
        product_df = df[df['product_id'] == selected_product].copy()
        product_df = product_df.sort_values('date')
        
        # Metrics row
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            current = historical_stats.get('current', 0)
            st.metric("Current Stock", f"{current:,.0f}")
        
        with col2:
            if forecast.get('yhat'):
                final_pred = forecast['yhat'][-1]
                change = ((final_pred / current) - 1) * 100 if current > 0 else 0
                st.metric(
                    f"Week {len(forecast['yhat'])} Forecast",
                    f"{final_pred:,.0f}",
                    f"{change:+.1f}%"
                )
        
        with col3:
            if forecast.get('yhat_lower'):
                worst_case = min(forecast['yhat_lower'])
                st.metric("Worst Case", f"{worst_case:,.0f}")
        
        with col4:
            weights = forecast.get('fit_info', {}).get('weights', {})
            if weights:
                best_model = max(weights, key=weights.get)
                st.metric("Best Model", best_model.upper())
        
        # Chart
        st.markdown("#### Stock Level Forecast")
        
        # Prepare data for chart
        hist_dates = product_df['date'].dt.strftime('%Y-%m-%d').tolist()[-12:]  # Last 12 weeks
        hist_values = product_df['stock_level'].tolist()[-12:]
        
        forecast_dates = forecast.get('dates', [])
        forecast_values = forecast.get('yhat', [])
        lower_bounds = forecast.get('yhat_lower', [])
        upper_bounds = forecast.get('yhat_upper', [])
        
        # Combine for chart
        all_dates = hist_dates + forecast_dates
        
        # Build series
        series = [
            {
                "name": "Historical",
                "type": "line",
                "data": hist_values + [None] * len(forecast_dates),
                "lineStyle": {"color": "#5D4E37", "width": 2},
                "itemStyle": {"color": "#5D4E37"},
                "symbol": "circle",
                "symbolSize": 6
            },
            {
                "name": "Forecast",
                "type": "line",
                "data": [None] * (len(hist_values) - 1) + [hist_values[-1]] + forecast_values,
                "lineStyle": {"color": "#8B7355", "width": 2, "type": "dashed"},
                "itemStyle": {"color": "#8B7355"},
                "symbol": "diamond",
                "symbolSize": 8
            }
        ]
        
        # Add confidence interval
        if lower_bounds and upper_bounds:
            series.append({
                "name": "Lower Bound",
                "type": "line",
                "data": [None] * len(hist_values) + lower_bounds,
                "lineStyle": {"opacity": 0},
                "symbol": "none",
                "stack": "confidence"
            })
            series.append({
                "name": "Upper Bound",
                "type": "line",
                "data": [None] * len(hist_values) + upper_bounds,
                "lineStyle": {"opacity": 0},
                "symbol": "none",
                "areaStyle": {"opacity": 0.2, "color": "#C9B8A8"},
                "stack": "confidence"
            })
        
        option = {
            "title": {
                "text": f"Stock Forecast - {selected_product}",
                "left": "center",
                "textStyle": {"color": "#3E3328", "fontSize": 16, "fontWeight": "normal"}
            },
            "tooltip": {
                "trigger": "axis",
                "backgroundColor": "rgba(255, 255, 255, 0.95)",
                "borderColor": "#8B7355"
            },
            "legend": {
                "data": ["Historical", "Forecast"],
                "top": "30",
                "textStyle": {"color": "#3E3328"}
            },
            "grid": {
                "left": "3%",
                "right": "4%",
                "bottom": "10%",
                "top": "20%",
                "containLabel": True
            },
            "xAxis": {
                "type": "category",
                "data": all_dates,
                "boundaryGap": False,
                "axisLine": {"lineStyle": {"color": "#8B7355"}},
                "axisLabel": {"color": "#5D4E37", "rotate": 45}
            },
            "yAxis": {
                "type": "value",
                "name": "Stock Level",
                "nameTextStyle": {"color": "#5D4E37"},
                "axisLine": {"lineStyle": {"color": "#8B7355"}},
                "axisLabel": {"color": "#5D4E37"},
                "splitLine": {"lineStyle": {"color": "#E8D7C3", "type": "dashed"}}
            },
            "series": series
        }
        
        st_echarts(options=option, height="400px")
        
        # Model weights
        with st.expander("🔧 Model Weights"):
            weights = forecast.get('fit_info', {}).get('weights', {})
            if weights:
                weight_df = pd.DataFrame([
                    {"Model": k.upper(), "Weight": f"{v*100:.1f}%"}
                    for k, v in sorted(weights.items(), key=lambda x: -x[1])
                ])
                st.dataframe(weight_df, use_container_width=True)
            
            # Individual predictions
            individual = forecast.get('fit_info', {}).get('individual_predictions', {})
            if individual:
                st.markdown("**Individual Model Predictions:**")
                pred_df = pd.DataFrame(individual)
                pred_df.index = [f"Week {i+1}" for i in range(len(pred_df))]
                st.dataframe(pred_df.round(0), use_container_width=True)
        
        # AI Analysis (if available)
        if 'agents' in result:
            st.markdown("---")
            st.markdown("### 🤖 AI Analysis")
            
            agents = result['agents']
            
            # Tabs for different analyses
            tab1, tab2, tab3, tab4 = st.tabs([
                "📊 Data Analysis",
                "🔮 Forecast Interpretation",
                "📦 Inventory Strategy",
                "✅ Validation"
            ])
            
            with tab1:
                if 'data_analysis' in agents:
                    st.json(agents['data_analysis'])
            
            with tab2:
                if 'forecast_interpretation' in agents:
                    st.json(agents['forecast_interpretation'])
            
            with tab3:
                if 'inventory_recommendation' in agents:
                    st.json(agents['inventory_recommendation'])
            
            with tab4:
                if 'validation' in agents:
                    st.json(agents['validation'])
        
        # Final Report
        if 'final_report' in result and result['final_report']:
            st.markdown("---")
            st.markdown("### 📝 Executive Report")
            
            st.markdown(f"""
            <div style="background-color: #F5F5DC; padding: 2rem; border-radius: 4px;
                        border-left: 4px solid #5D4E37; color: #3E3328; line-height: 1.8;">
                {result['final_report']}
            </div>
            """, unsafe_allow_html=True)
        
        # Export options
        st.markdown("---")
        col1, col2 = st.columns(2)
        
        with col1:
            # Export forecast data
            export_df = pd.DataFrame({
                'date': forecast_dates,
                'forecast': forecast_values,
                'lower_bound': lower_bounds,
                'upper_bound': upper_bounds
            })
            csv = export_df.to_csv(index=False)
            st.download_button(
                "📥 Download Forecast CSV",
                csv,
                f"forecast_{selected_product}_{datetime.now().strftime('%Y%m%d')}.csv",
                "text/csv"
            )
        
        with col2:
            # Export full report
            if 'final_report' in result:
                st.download_button(
                    "📄 Download Report",
                    result['final_report'],
                    f"report_{selected_product}_{datetime.now().strftime('%Y%m%d')}.md",
                    "text/markdown"
                )


if __name__ == "__main__":
    show()
