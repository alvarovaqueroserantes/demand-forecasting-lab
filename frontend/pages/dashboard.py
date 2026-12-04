import streamlit as st
import pandas as pd
import os
from streamlit_echarts import st_echarts

def show():
    st.title("Operations Dashboard")
    st.markdown("### Acme Retail Inventory Overview")
    
    data_path = os.path.join(os.path.dirname(__file__), '..', '..', 'datasets', 'retail_store_inventory.csv')
    
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        df.columns = [col.strip() for col in df.columns]
        df['Date'] = pd.to_datetime(df['Date'])
        
        # Calculate comprehensive metrics
        total_products = df['Product ID'].nunique()
        total_stores = df['Store ID'].nunique()
        total_sales = df['Units Sold'].sum()
        avg_price = df['Price'].mean()
        avg_discount = df['Discount'].mean()
        
        # Trend calculations
        recent_week = df[df['Date'] >= df['Date'].max() - pd.Timedelta(days=7)]
        previous_week = df[(df['Date'] >= df['Date'].max() - pd.Timedelta(days=14)) & 
                          (df['Date'] < df['Date'].max() - pd.Timedelta(days=7))]
        
        sales_trend = ((recent_week['Units Sold'].sum() - previous_week['Units Sold'].sum()) / 
                      previous_week['Units Sold'].sum() * 100) if len(previous_week) > 0 else 0
        
        inventory_trend = ((recent_week['Inventory Level'].mean() - previous_week['Inventory Level'].mean()) / 
                          previous_week['Inventory Level'].mean() * 100) if len(previous_week) > 0 else 0
        
        # Header metrics with fine-line cards
        st.markdown("#### Key Performance Indicators")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div style="border: 1px solid #C9B8A8; border-radius: 2px; padding: 1.25rem; background: linear-gradient(135deg, #FFFFFF 0%, #F5F5DC 100%);">
                <p style="color: #8B7355; font-size: 0.75rem; margin: 0; letter-spacing: 1px; text-transform: uppercase;">Total Products</p>
                <h2 style="color: #3E3328; margin: 0.5rem 0 0 0; font-weight: 300;">{total_products:,}</h2>
                <p style="color: #5D4E37; font-size: 0.7rem; margin: 0.25rem 0 0 0;">Active SKUs</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div style="border: 1px solid #C9B8A8; border-radius: 2px; padding: 1.25rem; background: linear-gradient(135deg, #FFFFFF 0%, #F5F5DC 100%);">
                <p style="color: #8B7355; font-size: 0.75rem; margin: 0; letter-spacing: 1px; text-transform: uppercase;">Store Network</p>
                <h2 style="color: #3E3328; margin: 0.5rem 0 0 0; font-weight: 300;">{total_stores}</h2>
                <p style="color: #5D4E37; font-size: 0.7rem; margin: 0.25rem 0 0 0;">Locations</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            trend_color = "#2E7D32" if sales_trend > 0 else "#C62828"
            trend_symbol = "↑" if sales_trend > 0 else "↓"
            st.markdown(f"""
            <div style="border: 1px solid #C9B8A8; border-radius: 2px; padding: 1.25rem; background: linear-gradient(135deg, #FFFFFF 0%, #F5F5DC 100%);">
                <p style="color: #8B7355; font-size: 0.75rem; margin: 0; letter-spacing: 1px; text-transform: uppercase;">Total Sales</p>
                <h2 style="color: #3E3328; margin: 0.5rem 0 0 0; font-weight: 300;">{total_sales:,.0f}</h2>
                <p style="color: {trend_color}; font-size: 0.7rem; margin: 0.25rem 0 0 0;">{trend_symbol} {abs(sales_trend):.1f}% vs last week</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            inv_trend_color = "#2E7D32" if inventory_trend > 0 else "#C62828"
            inv_trend_symbol = "↑" if inventory_trend > 0 else "↓"
            st.markdown(f"""
            <div style="border: 1px solid #C9B8A8; border-radius: 2px; padding: 1.25rem; background: linear-gradient(135deg, #FFFFFF 0%, #F5F5DC 100%);">
                <p style="color: #8B7355; font-size: 0.75rem; margin: 0; letter-spacing: 1px; text-transform: uppercase;">Avg Inventory</p>
                <h2 style="color: #3E3328; margin: 0.5rem 0 0 0; font-weight: 300;">{df['Inventory Level'].mean():.0f}</h2>
                <p style="color: {inv_trend_color}; font-size: 0.7rem; margin: 0.25rem 0 0 0;">{inv_trend_symbol} {abs(inventory_trend):.1f}% vs last week</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<div style='margin: 2rem 0;'></div>", unsafe_allow_html=True)
        
        # Secondary metrics row
        st.markdown("#### Financial Overview")
        col1, col2, col3 = st.columns(3)
        
        revenue = (df['Units Sold'] * df['Price']).sum()
        
        with col1:
            st.markdown(f"""
            <div style="border-left: 3px solid #5D4E37; padding-left: 1rem; background-color: #FAFAF8;">
                <p style="color: #8B7355; font-size: 0.7rem; margin: 0; text-transform: uppercase;">Total Revenue</p>
                <h3 style="color: #3E3328; margin: 0.25rem 0; font-weight: 300;">${revenue:,.0f}</h3>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div style="border-left: 3px solid #5D4E37; padding-left: 1rem; background-color: #FAFAF8;">
                <p style="color: #8B7355; font-size: 0.7rem; margin: 0; text-transform: uppercase;">Avg Price Point</p>
                <h3 style="color: #3E3328; margin: 0.25rem 0; font-weight: 300;">${avg_price:.2f}</h3>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div style="border-left: 3px solid #5D4E37; padding-left: 1rem; background-color: #FAFAF8;">
                <p style="color: #8B7355; font-size: 0.7rem; margin: 0; text-transform: uppercase;">Avg Discount</p>
                <h3 style="color: #3E3328; margin: 0.25rem 0; font-weight: 300;">{avg_discount:.1f}%</h3>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<div style='margin: 2rem 0;'></div>", unsafe_allow_html=True)
        
        # Weekly Performance Analysis  
        st.markdown("#### Weekly Performance Analysis")
        
        weekly_data = df.groupby(df['Date'].dt.to_period('W')).agg({
            'Units Sold': 'sum',
            'Inventory Level': 'mean'
        }).tail(4)
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("""
            <div style="border: 1px solid #E8D7C3; border-radius: 2px; padding: 1.5rem; background-color: #FEFEFE;">
                <h4 style="color: #5D4E37; font-weight: 300; margin: 0 0 1rem 0;">Last 4 Weeks Trend</h4>
            """, unsafe_allow_html=True)
            
            sales = weekly_data['Units Sold'].tolist()
            for i, sale in enumerate(sales):
                bar_width = (sale / max(sales)) * 100
                st.markdown(f"""
                <div style="margin: 0.75rem 0;">
                    <div style="display: flex; justify-content: space-between; margin-bottom: 0.25rem;">
                        <span style="color: #8B7355; font-size: 0.75rem;">Week {i+1}</span>
                        <span style="color: #3E3328; font-size: 0.75rem; font-weight: 500;">{sale:,.0f} units</span>
                    </div>
                    <div style="background-color: #F5F5DC; height: 8px; border-radius: 1px;">
                        <div style="background: linear-gradient(90deg, #5D4E37 0%, #8B7355 100%); height: 100%; width: {bar_width}%;"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("</div>", unsafe_allow_html=True)
        
        with col2:
            top_category = df.groupby('Category')['Units Sold'].sum().idxmax()
            top_category_sales = df.groupby('Category')['Units Sold'].sum().max()
            
            st.markdown(f"""
            <div style="border: 1px solid #E8D7C3; border-radius: 2px; padding: 1.5rem; background-color: #FEFEFE; height: 100%;">
                <h4 style="color: #5D4E37; font-weight: 300; margin: 0 0 1rem 0;">Top Category</h4>
                <h2 style="color: #3E3328; font-weight: 300; margin: 0.5rem 0;">{top_category}</h2>
                <p style="color: #8B7355; font-size: 0.85rem; margin: 0.5rem 0 0 0;">{top_category_sales:,.0f} units sold</p>
                <div style="margin-top: 1.5rem; padding-top: 1rem; border-top: 1px solid #F5F5DC;">
                    <p style="color: #8B7355; font-size: 0.7rem; margin: 0;">Market Share</p>
                    <p style="color: #3E3328; font-size: 1.1rem; font-weight: 300; margin: 0.25rem 0 0 0;">{(top_category_sales / df['Units Sold'].sum() * 100):.1f}%</p>
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<div style='margin: 2rem 0;'></div>", unsafe_allow_html=True)
        
        # Recent data table
        st.markdown("### Recent Inventory Data")
        display_df = df.head(20)[['Date', 'Store ID', 'Product ID', 'Category', 'Region', 
                                    'Inventory Level', 'Units Sold', 'Units Ordered', 
                                    'Demand Forecast', 'Price', 'Discount', 
                                    'Weather Condition', 'Holiday/Promotion', 'Seasonality']]
        st.dataframe(display_df, width=800)
        
    else:
        st.error("Dataset not found. Please ensure the data file exists.")
