import streamlit as st
import pandas as pd
import os
from streamlit_echarts import st_echarts

def show():
    st.title("Product Management")
    st.markdown("### Manage inventory across stores and products")
    
    data_path = os.path.join(os.path.dirname(__file__), '..', '..', 'datasets', 'retail_store_inventory.csv')
    
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        df.columns = [col.strip() for col in df.columns]
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
        
        # Filters section with elegant design
        st.markdown("#### Filters")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            categories = ['All'] + sorted(df['Category'].unique().tolist())
            selected_category = st.selectbox("Category", categories)
        
        with col2:
            regions = ['All'] + sorted(df['Region'].unique().tolist())
            selected_region = st.selectbox("Region", regions)
        
        with col3:
            stores = ['All'] + sorted(df['Store ID'].unique().tolist())
            selected_store = st.selectbox("Store", stores)
        
        with col4:
            status_options = ['All', 'HEALTHY', 'MONITOR', 'RESTOCK']
            selected_status = st.selectbox("Status", status_options)
        
        # Apply filters
        filtered_df = df.copy()
        if selected_category != 'All':
            filtered_df = filtered_df[filtered_df['Category'] == selected_category]
        if selected_region != 'All':
            filtered_df = filtered_df[filtered_df['Region'] == selected_region]
        if selected_store != 'All':
            filtered_df = filtered_df[filtered_df['Store ID'] == selected_store]
        
        st.markdown("<div style='margin: 2rem 0;'></div>", unsafe_allow_html=True)
        
        # Product overview cards
        st.markdown("#### Product Portfolio Overview")
        
        product_summary = filtered_df.groupby('Product ID').agg({
            'Inventory Level': 'mean',
            'Units Sold': 'sum',
            'Demand Forecast': 'mean',
            'Price': 'mean',
            'Discount': 'mean'
        }).round(2)
        
        # Add status indicator
        def get_status(row):
            if row['Inventory Level'] < 50:
                return 'RESTOCK', '#C62828'
            elif row['Inventory Level'] < 100:
                return 'MONITOR', '#F57C00'
            else:
                return 'HEALTHY', '#2E7D32'
        
        product_summary[['Status', 'Status_Color']] = product_summary.apply(
            lambda row: pd.Series(get_status(row)), axis=1)
        
        if selected_status != 'All':
            product_summary = product_summary[product_summary['Status'] == selected_status]
        
        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)
        
        total_products = len(product_summary)
        total_inv = product_summary['Inventory Level'].sum()
        avg_turnover = (product_summary['Units Sold'].sum() / total_inv * 100) if total_inv > 0 else 0
        restock_needed = len(product_summary[product_summary['Status'] == 'RESTOCK'])
        
        with col1:
            st.markdown(f"""
            <div style="border: 1px solid #C9B8A8; border-radius: 2px; padding: 1.25rem; background: linear-gradient(135deg, #FFFFFF 0%, #F5F5DC 100%);">
                <p style="color: #8B7355; font-size: 0.75rem; margin: 0; text-transform: uppercase; letter-spacing: 1px;">Total Products</p>
                <h2 style="color: #3E3328; margin: 0.5rem 0 0 0; font-weight: 300;">{total_products}</h2>
                <p style="color: #5D4E37; font-size: 0.7rem; margin: 0.25rem 0 0 0;">In portfolio</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div style="border: 1px solid #C9B8A8; border-radius: 2px; padding: 1.25rem; background: linear-gradient(135deg, #FFFFFF 0%, #F5F5DC 100%);">
                <p style="color: #8B7355; font-size: 0.75rem; margin: 0; text-transform: uppercase; letter-spacing: 1px;">Total Inventory</p>
                <h2 style="color: #3E3328; margin: 0.5rem 0 0 0; font-weight: 300;">{total_inv:,.0f}</h2>
                <p style="color: #5D4E37; font-size: 0.7rem; margin: 0.25rem 0 0 0;">Units available</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div style="border: 1px solid #C9B8A8; border-radius: 2px; padding: 1.25rem; background: linear-gradient(135deg, #FFFFFF 0%, #F5F5DC 100%);">
                <p style="color: #8B7355; font-size: 0.75rem; margin: 0; text-transform: uppercase; letter-spacing: 1px;">Turnover Rate</p>
                <h2 style="color: #3E3328; margin: 0.5rem 0 0 0; font-weight: 300;">{avg_turnover:.1f}%</h2>
                <p style="color: #5D4E37; font-size: 0.7rem; margin: 0.25rem 0 0 0;">Inventory efficiency</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            status_color = "#C62828" if restock_needed > 0 else "#2E7D32"
            st.markdown(f"""
            <div style="border: 1px solid #C9B8A8; border-radius: 2px; padding: 1.25rem; background: linear-gradient(135deg, #FFFFFF 0%, #F5F5DC 100%);">
                <p style="color: #8B7355; font-size: 0.75rem; margin: 0; text-transform: uppercase; letter-spacing: 1px;">Restock Alerts</p>
                <h2 style="color: {status_color}; margin: 0.5rem 0 0 0; font-weight: 300;">{restock_needed}</h2>
                <p style="color: #5D4E37; font-size: 0.7rem; margin: 0.25rem 0 0 0;">Products need attention</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<div style='margin: 2rem 0;'></div>", unsafe_allow_html=True)
        
        # Inventory status visualization
        st.markdown("#### Inventory Status Distribution")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Status breakdown bar chart
            status_counts = product_summary['Status'].value_counts()
            
            # Convert to Python int to avoid JSON serialization error
            option = {
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                "xAxis": {
                    "type": "category",
                    "data": status_counts.index.tolist(),
                    "axisLine": {"lineStyle": {"color": "#8B7355"}},
                    "axisLabel": {"color": "#5D4E37"}
                },
                "yAxis": {
                    "type": "value",
                    "axisLine": {"lineStyle": {"color": "#8B7355"}},
                    "axisLabel": {"color": "#5D4E37"},
                    "splitLine": {"lineStyle": {"color": "#E8D7C3", "type": "dashed"}}
                },
                "series": [{
                    "type": "bar",
                    "data": [
                        {
                            "value": int(status_counts.get('HEALTHY', 0)),
                            "itemStyle": {"color": "#2E7D32"}
                        },
                        {
                            "value": int(status_counts.get('MONITOR', 0)),
                            "itemStyle": {"color": "#F57C00"}
                        },
                        {
                            "value": int(status_counts.get('RESTOCK', 0)),
                            "itemStyle": {"color": "#C62828"}
                        }
                    ],
                    "barWidth": "50%"
                }]
            }
            st_echarts(options=option, height="300px")
        
        with col2:
            # Status breakdown cards
            st.markdown("""
            <div style="border: 1px solid #E8D7C3; border-radius: 2px; padding: 1.5rem; background-color: #FEFEFE;">
                <h4 style="color: #5D4E37; font-weight: 300; margin: 0 0 1rem 0;">Status Breakdown</h4>
            """, unsafe_allow_html=True)
            
            for status, color in [('HEALTHY', '#2E7D32'), ('MONITOR', '#F57C00'), ('RESTOCK', '#C62828')]:
                count = status_counts.get(status, 0)
                percentage = (count / total_products * 100) if total_products > 0 else 0
                st.markdown(f"""
                <div style="margin: 0.75rem 0;">
                    <div style="display: flex; justify-content: space-between; margin-bottom: 0.25rem;">
                        <span style="color: {color}; font-size: 0.75rem; font-weight: 500;">{status}</span>
                        <span style="color: #3E3328; font-size: 0.75rem;">{count} ({percentage:.1f}%)</span>
                    </div>
                    <div style="background-color: #F5F5DC; height: 6px; border-radius: 1px;">
                        <div style="background-color: {color}; height: 100%; width: {percentage}%; border-radius: 1px;"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("</div>", unsafe_allow_html=True)
        
        st.markdown("<div style='margin: 2rem 0;'></div>", unsafe_allow_html=True)
        
        # Product details table
        st.markdown("#### Product Details")
        
        # Format the display
        display_summary = product_summary[['Inventory Level', 'Units Sold', 'Demand Forecast', 'Price', 'Discount', 'Status']].copy()
        display_summary.columns = ['Avg Inventory', 'Total Sales', 'Avg Forecast', 'Avg Price', 'Avg Discount', 'Status']
        
        st.dataframe(display_summary, width=800)
        
        # Export option
        st.markdown("<div style='margin: 1.5rem 0;'></div>", unsafe_allow_html=True)
        csv = display_summary.to_csv(index=True)
        st.download_button(
            label="Export to CSV",
            data=csv,
            file_name="product_summary.csv",
            mime="text/csv",
        )
    
    else:
        st.error("Dataset not found. Please ensure the data file exists.")
