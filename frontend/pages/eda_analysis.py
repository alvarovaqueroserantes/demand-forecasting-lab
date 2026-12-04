"""
EDA Analysis Page
=================
Comprehensive Exploratory Data Analysis for retail stock data.
Provides deep insights into stock patterns, anomalies, and data quality.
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
    st.title("🔍 Exploratory Data Analysis")
    st.markdown("### Deep Analysis of Stock Patterns & Data Quality")
    
    # Header info
    st.markdown("""
    <div style="border: 1px solid #C9B8A8; border-radius: 2px; padding: 1.5rem; 
                background: linear-gradient(135deg, #FFFFFF 0%, #F5F5DC 100%); margin-bottom: 2rem;">
        <p style="color: #8B7355; font-size: 0.9rem; margin: 0; line-height: 1.6;">
            Comprehensive analysis of your stock data including pattern detection, 
            anomaly identification, replenishment cycle analysis, and data quality assessment.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load data
    data_path = os.path.join(
        os.path.dirname(__file__), '..', '..', 
        'datasets', 'Test_forecasting - Hoja 1.csv'
    )
    
    df = None
    
    if os.path.exists(data_path):
        try:
            from preprocessing.weekly_adapter import load_weekly_stock_data, prepare_for_forecasting, get_product_summary
            
            with st.spinner("Loading data..."):
                df = load_weekly_stock_data(data_path)
                df = prepare_for_forecasting(df, target_col='stock_level')
            
            st.success(f"✓ Loaded {df['product_id'].nunique()} products, {len(df)} data points")
            
        except Exception as e:
            st.error(f"Error loading data: {e}")
            st.code(traceback.format_exc())
            return
    else:
        st.error("Data file not found")
        return
    
    # Run EDA button
    if st.button("🔬 Run Complete EDA", type="primary", use_container_width=True):
        with st.spinner("Analyzing data..."):
            try:
                from eda import EDAReportGenerator, StockAnalyzer, AnomalyDetector, ReplenishmentDetector
                
                # Generate EDA report
                eda_generator = EDAReportGenerator(language='en')
                report = eda_generator.generate_full_report(
                    df, 
                    product_col='product_id',
                    stock_col='stock_level',
                    date_col='date'
                )
                
                st.session_state['eda_report'] = report
                st.success("✓ EDA Complete!")
                
            except Exception as e:
                st.error(f"EDA Error: {e}")
                st.code(traceback.format_exc())
                return
    
    # Display results
    if 'eda_report' in st.session_state:
        report = st.session_state['eda_report']
        
        st.markdown("---")
        
        # Executive Summary
        st.markdown("### 📋 Executive Summary")
        st.markdown(report['executive_summary'])
        
        # Risk Assessment
        st.markdown("---")
        st.markdown("### ⚠️ Risk Assessment")
        
        risk = report['risk_assessment']
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            risk_color = {
                'critical': '#FF4444',
                'high': '#FF8800',
                'normal': '#44AA44'
            }.get(risk['overall_risk_level'], '#888888')
            
            st.markdown(f"""
            <div style="text-align: center; padding: 1rem; background: {risk_color}20; 
                        border-radius: 8px; border: 2px solid {risk_color};">
                <h2 style="color: {risk_color}; margin: 0;">{risk['overall_risk_level'].upper()}</h2>
                <p style="color: #666; margin: 0.5rem 0 0 0;">Overall Risk Level</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.metric("Critical Products", len(risk['critical_products']))
        
        with col3:
            st.metric("High Risk Products", len(risk['high_risk_products']))
        
        # Critical products table
        if risk['critical_products']:
            st.markdown("#### 🚨 Critical Products (Immediate Action Required)")
            critical_df = pd.DataFrame(risk['critical_products'])
            st.dataframe(critical_df, use_container_width=True)
        
        # Stockout risks
        if risk['stockout_risks']:
            st.markdown("#### 📉 Stockout Risk (Next 4 Weeks)")
            stockout_df = pd.DataFrame(risk['stockout_risks'])
            stockout_df['probability'] = stockout_df['probability'].apply(lambda x: f"{x*100:.1f}%")
            st.dataframe(stockout_df, use_container_width=True)
        
        # Data Quality
        st.markdown("---")
        st.markdown("### 📊 Data Quality")
        
        quality = report['data_quality']
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            score_color = '#44AA44' if quality['quality_score'] >= 80 else '#FF8800' if quality['quality_score'] >= 60 else '#FF4444'
            st.markdown(f"""
            <div style="text-align: center; padding: 1rem; background: {score_color}20; 
                        border-radius: 8px; border: 2px solid {score_color};">
                <h2 style="color: {score_color}; margin: 0;">{quality['quality_score']}/100</h2>
                <p style="color: #666; margin: 0.5rem 0 0 0;">Quality Score</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.metric("Completeness", f"{quality['completeness']*100:.1f}%")
        
        with col3:
            st.metric("Issues Found", len(quality['issues']))
        
        if quality['issues']:
            with st.expander("View Data Quality Issues"):
                issues_df = pd.DataFrame(quality['issues'])
                st.dataframe(issues_df, use_container_width=True)
        
        # Product Analysis
        st.markdown("---")
        st.markdown("### 📦 Product Analysis")
        
        # Product selector
        products = list(report['product_analyses'].keys())
        selected_product = st.selectbox("Select Product", products)
        
        if selected_product:
            analysis = report['product_analyses'][selected_product]
            pattern = analysis['pattern_analysis']
            
            # Metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Current Stock", f"{pattern['current_stock']:,.0f}")
            
            with col2:
                weeks = pattern['weeks_of_stock']
                weeks_str = f"{weeks:.1f}" if weeks < 100 else "∞"
                st.metric("Weeks of Stock", weeks_str)
            
            with col3:
                st.metric("Weekly Consumption", f"{pattern['avg_weekly_consumption']:,.0f}")
            
            with col4:
                risk_emoji = {'critical': '🔴', 'high': '🟠', 'medium': '🟡', 'low': '🟢'}
                st.metric("Risk Level", f"{risk_emoji.get(pattern['risk_level'], '⚪')} {pattern['risk_level'].upper()}")
            
            # Pattern details
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Stock Pattern**")
                st.write(f"- Trend: {pattern['trend_direction']}")
                st.write(f"- Velocity: {pattern['velocity_class']}")
                st.write(f"- Pattern Type: {pattern['pattern_type']}")
                st.write(f"- Health Score: {pattern['health_score']:.0f}/100")
            
            with col2:
                st.markdown("**Replenishment Analysis**")
                repl = analysis['replenishment']
                st.write(f"- Events Detected: {repl['count']}")
                st.write(f"- Avg Quantity: {repl['avg_quantity']:,.0f}")
                st.write(f"- Avg Cycle: {repl['avg_cycle_weeks']:.1f} weeks")
                st.write(f"- Regularity: {repl['regularity']}")
            
            # Anomalies
            anomalies = analysis['anomalies']
            if anomalies['total_count'] > 0:
                st.markdown("**Anomalies Detected**")
                st.write(f"- Total: {anomalies['total_count']}")
                st.write(f"- By Type: {anomalies['by_type']}")
                st.write(f"- By Severity: {anomalies['by_severity']}")
            
            # Visualization
            st.markdown("#### Stock History")
            
            product_df = df[df['product_id'] == selected_product].sort_values('date')
            
            option = {
                "title": {
                    "text": f"Stock Level - {selected_product}",
                    "left": "center",
                    "textStyle": {"color": "#3E3328", "fontSize": 14}
                },
                "tooltip": {"trigger": "axis"},
                "xAxis": {
                    "type": "category",
                    "data": product_df['date'].dt.strftime('%Y-%m-%d').tolist(),
                    "axisLabel": {"rotate": 45, "color": "#5D4E37"}
                },
                "yAxis": {
                    "type": "value",
                    "name": "Stock Level",
                    "axisLabel": {"color": "#5D4E37"}
                },
                "series": [{
                    "data": product_df['stock_level'].tolist(),
                    "type": "line",
                    "smooth": True,
                    "lineStyle": {"color": "#5D4E37", "width": 2},
                    "areaStyle": {"color": "rgba(93, 78, 55, 0.1)"}
                }]
            }
            
            st_echarts(options=option, height="300px")
        
        # Recommendations
        st.markdown("---")
        st.markdown("### 💡 Recommendations")
        
        for rec in report['recommendations'][:10]:
            priority_color = {
                'CRITICAL': '#FF4444',
                'HIGH': '#FF8800',
                'MEDIUM': '#FFCC00',
                'LOW': '#44AA44'
            }.get(rec['priority'], '#888888')
            
            st.markdown(f"""
            <div style="padding: 0.75rem; margin: 0.5rem 0; background: {priority_color}10; 
                        border-left: 4px solid {priority_color}; border-radius: 4px;">
                <strong style="color: {priority_color};">[{rec['priority']}]</strong> 
                <span style="color: #3E3328;">{rec['action']}</span>
                <br><small style="color: #666;">Reason: {rec['reason']}</small>
            </div>
            """, unsafe_allow_html=True)
        
        # Export
        st.markdown("---")
        
        # Export markdown report
        md_report = eda_generator.to_markdown(report)
        st.download_button(
            "📥 Download Full EDA Report",
            md_report,
            f"eda_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
            "text/markdown"
        )


if __name__ == "__main__":
    show()
