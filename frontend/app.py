import streamlit as st
import pandas as pd
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from streamlit_echarts import st_echarts

# Page configuration
st.set_page_config(
    page_title="Acme Retail - Operations Platform",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for minimalist white and dark brown theme
st.markdown("""
<style>
    /* Main theme colors */
    :root {
        --primary-brown: #5D4E37;
        --dark-brown: #3E3328;
        --light-brown: #8B7355;
        --sidebar-brown: #C9B8A8;
        --sidebar-text: #3E3328;
        --cream: #F5F5DC;
        --white: #FFFFFF;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Hide automatic page navigation */
    [data-testid="stSidebarNav"] {
        display: none;
    }
    
    section[data-testid="stSidebarNav"] {
        display: none !important;
    }
    
    .css-1544g2n {
        display: none;
    }
    
    
    /* Main container */
    .main {
        background-color: var(--white);
    }
    
    /* Sidebar styling - Lighter and more beautiful */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #D4C4B0 0%, #C9B8A8 100%);
        border-right: 1px solid #8B7355;
    }
    
    [data-testid="stSidebar"] * {
        color: var(--sidebar-text) !important;
    }
    
    [data-testid="stSidebar"] h1, 
    [data-testid="stSidebar"] h2, 
    [data-testid="stSidebar"] h3 {
        color: var(--dark-brown) !important;
        font-weight: 300 !important;
    }
    
    /* Sidebar navigation buttons - Clean professional style */
    [data-testid="stSidebar"] .stRadio > div {
        gap: 0.5rem;
    }
    
    [data-testid="stSidebar"] .stRadio label {
        background-color: transparent !important;
        padding: 0.75rem 1.25rem !important;
        border-radius: 2px !important;
        margin: 0.15rem 0 !important;
        transition: all 0.2s ease !important;
        border-left: 3px solid transparent !important;
        font-weight: 300 !important;
        letter-spacing: 0.5px !important;
    }
    
    [data-testid="stSidebar"] .stRadio label:hover {
        background-color: rgba(62, 51, 40, 0.1) !important;
        border-left: 3px solid #5D4E37 !important;
        transform: translateX(2px);
    }
    
    [data-testid="stSidebar"] .stRadio label[data-checked="true"] {
        background-color: rgba(62, 51, 40, 0.15) !important;
        border-left: 3px solid #5D4E37 !important;
        font-weight: 400 !important;
    }
    
    
    /* Headers */
    h1, h2, h3 {
        color: var(--dark-brown);
        font-weight: 300;
        letter-spacing: 1px;
    }
    
    /* Buttons */
    .stButton>button {
        background-color: var(--primary-brown);
        color: white;
        border: none;
        border-radius: 2px;
        padding: 0.5rem 2rem;
        font-weight: 300;
        letter-spacing: 0.5px;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        background-color: var(--dark-brown);
        border: 1px solid var(--primary-brown);
    }
    
    /* Cards */
    .metric-card {
        background-color: var(--white);
        border: 1px solid var(--light-brown);
        border-radius: 4px;
        padding: 1.5rem;
        box-shadow: 0 1px 3px rgba(93, 78, 55, 0.1);
    }
    
    /* Dividers */
    hr {
        border: none;
        border-top: 1px solid var(--light-brown);
        margin: 2rem 0;
    }
    
    /* Inputs - All styled consistently */
    .stTextInput>div>div>input,
    .stSelectbox>div>div>select,
    .stTextArea>div>div>textarea,
    .stNumberInput>div>div>input {
        border: 1px solid #C9B8A8 !important;
        border-radius: 2px !important;
        color: #3E3328 !important;
        background-color: #FEFEFE !important;
        padding: 0.5rem 0.75rem !important;
        font-weight: 300 !important;
    }
    
    .stTextInput>div>div>input:focus,
    .stSelectbox>div>div>select:focus,
    .stTextArea>div>div>textarea:focus,
    .stNumberInput>div>div>input:focus {
        border-color: #5D4E37 !important;
        box-shadow: 0 0 0 1px #5D4E37 !important;
    }
    
    /* Slider styling */
    .stSlider>div>div>div>div {
        background-color: #F5F5DC !important;
    }
    
    .stSlider>div>div>div>div>div {
        background-color: #5D4E37 !important;
    }
    
    .stSlider>div>div>div>div>div>div {
        background-color: #5D4E37 !important;
        border: 2px solid #5D4E37 !important;
    }
    
    /* Button styling - Consistent across all pages */
    .stButton>button {
        background: linear-gradient(135deg, #5D4E37 0%, #3E3328 100%) !important;
        color: white !important;
        border: 1px solid #5D4E37 !important;
        border-radius: 2px !important;
        padding: 0.5rem 2rem !important;
        font-weight: 300 !important;
        letter-spacing: 0.5px !important;
        transition: all 0.3s ease !important;
    }
    
    .stButton>button:hover {
        background: linear-gradient(135deg, #3E3328 0%, #5D4E37 100%) !important;
        border: 1px solid #8B7355 !important;
        transform: translateY(-1px);
        box-shadow: 0 2px 4px rgba(93, 78, 55, 0.2);
    }
    
    .stButton>button:active {
        transform: translateY(0);
    }
    
    /* Download button styling */
    .stDownloadButton>button {
        background-color: transparent !important;
        color: #5D4E37 !important;
        border: 1px solid #C9B8A8 !important;
        border-radius: 2px !important;
        padding: 0.5rem 1.5rem !important;
        font-weight: 300 !important;
        transition: all 0.3s ease !important;
    }
    
    .stDownloadButton>button:hover {
        background-color: #F5F5DC !important;
        border-color: #5D4E37 !important;
    }
    
    /* Metric styling */
    [data-testid="stMetric"] {
        background-color: transparent !important;
        padding: 0 !important;
    }
    
    [data-testid="stMetricLabel"] {
        color: #8B7355 !important;
        font-size: 0.75rem !important;
        text-transform: uppercase !important;
        letter-spacing: 1px !important;
        font-weight: 300 !important;
    }
    
    [data-testid="stMetricValue"] {
        color: #3E3328 !important;
        font-weight: 300 !important;
    }
    
    [data-testid="stMetricDelta"] {
        font-size: 0.7rem !important;
    }
    
    /* Dataframe styling */
    .stDataFrame {
        border: 1px solid #E8D7C3 !important;
        border-radius: 2px !important;
    }
    
    .stDataFrame thead tr th {
        background-color: #F5F5DC !important;
        color: #5D4E37 !important;
        font-weight: 400 !important;
        text-transform: uppercase !important;
        font-size: 0.75rem !important;
        letter-spacing: 0.5px !important;
        border-bottom: 1px solid #C9B8A8 !important;
    }
    
    .stDataFrame tbody tr:hover {
        background-color: #FAFAF8 !important;
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background-color: #F5F5DC !important;
        border: 1px solid #C9B8A8 !important;
        border-radius: 2px !important;
        color: #5D4E37 !important;
        font-weight: 300 !important;
    }
    
    .streamlit-expanderHeader:hover {
        background-color: #E8D7C3 !important;
    }
    
    .streamlit-expanderContent {
        border: 1px solid #E8D7C3 !important;
        border-top: none !important;
        background-color: #FEFEFE !important;
    }
    
    /* Success/Error/Warning/Info boxes */
    .stSuccess {
        background-color: rgba(46, 125, 50, 0.1) !important;
        border-left: 3px solid #2E7D32 !important;
        color: #1B5E20 !important;
        border-radius: 2px !important;
    }
    
    .stError {
        background-color: rgba(198, 40, 40, 0.1) !important;
        border-left: 3px solid #C62828 !important;
        color: #B71C1C !important;
        border-radius: 2px !important;
    }
    
    .stWarning {
        background-color: rgba(245, 124, 0, 0.1) !important;
        border-left: 3px solid #F57C00 !important;
        color: #E65100 !important;
        border-radius: 2px !important;
    }
    
    .stInfo {
        background-color: #F5F5DC !important;
        border-left: 3px solid #5D4E37 !important;
        color: #3E3328 !important;
        border-radius: 2px !important;
    }
    
    /* Spinner */
    .stSpinner > div {
        border-top-color: #5D4E37 !important;
    }
    
    /* Progress bar */
    .stProgress > div > div > div > div {
        background-color: #5D4E37 !important;
    }
    
    /* Checkbox and radio */
    .stCheckbox label {
        color: #3E3328 !important;
        font-weight: 300 !important;
    }
    
    .stRadio label {
        color: #3E3328 !important;
        font-weight: 300 !important;
    }
    
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
        border-bottom: 1px solid var(--light-brown);
    }
    
    .stTabs [data-baseweb="tab"] {
        color: var(--dark-brown);
        border: none;
        font-weight: 300;
    }
    
    .stTabs [aria-selected="true"] {
        border-bottom: 2px solid var(--primary-brown);
        color: var(--primary-brown);
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'trained_models' not in st.session_state:
    st.session_state.trained_models = {}
if 'system_prompt' not in st.session_state:
    # The world-class system prompt is now in InventoryAgent class
    # This is kept for backward compatibility and settings page
    st.session_state.system_prompt = """You are an elite AI Forecasting Expert for Acme Retail.
See the InventoryAgent class for the complete world-class system prompt used for forecasting."""


# Sidebar navigation
with st.sidebar:
    # Logo/Brand area
    st.markdown("""
    <div style="text-align: center; padding: 2rem 0 3rem 0;">
        <h1 style="color: #3E3328; font-weight: 300; letter-spacing: 2px; margin: 0; font-size: 1.8rem;">ACME LABS</h1>
        <p style="color: #8B7355; font-size: 0.85rem; margin: 0.5rem 0 0 0; letter-spacing: 1px;">OPERATIONS PLATFORM</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Main navigation
    page = st.radio(
        "Navigation",
        ["Dashboard", "EDA Analysis", "Weekly Forecast", "Training", "Product Management", "AI Settings"],
        label_visibility="collapsed"
    )
    
    # Footer section
    st.markdown("<div style='margin-top: 8rem;'></div>", unsafe_allow_html=True)
    
    st.markdown("""
    <div style="border-top: 1px solid rgba(255,255,255,0.2); padding-top: 1.5rem; margin-top: auto;">
        <p style="color: #8B7355; font-size: 0.75rem; margin: 0; text-align: center;">Version 1.0.0</p>
        <p style="color: #8B7355; font-size: 0.7rem; margin: 0.25rem 0 0 0; text-align: center;">Powered by AI</p>
    </div>
    """, unsafe_allow_html=True)

# Main content
if page == "Dashboard":
    from pages import dashboard
    dashboard.show()
elif page == "EDA Analysis":
    from pages import eda_analysis
    eda_analysis.show()
elif page == "Weekly Forecast":
    from pages import weekly_forecast
    weekly_forecast.show()
elif page == "Training":
    from pages import training
    training.show()
elif page == "Product Management":
    from pages import products
    products.show()
elif page == "AI Settings":
    from pages import settings
    settings.show()
