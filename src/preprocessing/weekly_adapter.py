"""
Weekly Stock Data Adapter
=========================
Transforms wide-format weekly stock data (products × weeks) into 
the long-format time series required by the forecasting engine.

Handles datasets like:
- Rows: Product names
- Columns: YYYYWW week codes (e.g., 202501, 202502, ...)
- Values: Stock levels after sales & arrivals
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict, Any, Optional
from datetime import datetime, timedelta
import logging
import re

logger = logging.getLogger(__name__)


def parse_week_code(week_code: str) -> Optional[datetime]:
    """
    Convert YYYYWW format to datetime (Monday of that week).
    E.g., '202501' -> 2024-12-30 (Week 1 of 2025 starts late Dec 2024)
    """
    try:
        code = str(week_code).strip()
        if len(code) != 6:
            return None
        year = int(code[:4])
        week = int(code[4:])
        # ISO week: Week 1 contains Jan 4th
        # Get the Monday of that week
        jan4 = datetime(year, 1, 4)
        week1_monday = jan4 - timedelta(days=jan4.weekday())
        target_monday = week1_monday + timedelta(weeks=week - 1)
        return target_monday
    except Exception:
        return None


def detect_week_columns(df: pd.DataFrame) -> List[str]:
    """
    Detect columns that look like YYYYWW week codes.
    """
    week_cols = []
    for col in df.columns:
        col_str = str(col).strip()
        if re.match(r'^\d{6}$', col_str):
            year = int(col_str[:4])
            week = int(col_str[4:])
            if 2020 <= year <= 2030 and 1 <= week <= 53:
                week_cols.append(col)
    return week_cols


def clean_numeric_value(val) -> float:
    """
    Clean numeric values that may have European formatting (dots as thousands).
    E.g., '7.762' could mean 7762 or 7.762 depending on context.
    """
    if pd.isna(val):
        return np.nan
    
    val_str = str(val).strip()
    
    # Handle values like '4053' (no decimal)
    if val_str.isdigit():
        return float(val_str)
    
    # Handle values like '7.762' - check if it's European thousands separator
    # If value has exactly one dot and 3 digits after, it's likely thousands
    if '.' in val_str and ',' not in val_str:
        parts = val_str.split('.')
        if len(parts) == 2:
            # If right part has 3 digits, it's thousands separator
            if len(parts[1]) == 3 and parts[1].isdigit():
                return float(val_str.replace('.', ''))
            # Otherwise it's a decimal
            return float(val_str)
    
    # Handle comma as decimal separator
    if ',' in val_str:
        val_str = val_str.replace('.', '').replace(',', '.')
    
    try:
        return float(val_str)
    except ValueError:
        return np.nan


def load_weekly_stock_data(filepath: str) -> pd.DataFrame:
    """
    Load and transform wide-format weekly stock data to long format.
    
    Input format:
        PRODUCT_NAME, 202501, 202502, 202503, ...
        Alpha-Lipoic Acid, 7.762, 7.958, 7.866, ...
        
    Output format:
        date, product_id, stock_level, week_code
    """
    logger.info(f"Loading weekly stock data from {filepath}")
    
    # Read CSV
    df = pd.read_csv(filepath)
    
    # First column is product name
    product_col = df.columns[0]
    df = df.rename(columns={product_col: 'product_name'})
    
    # Detect week columns
    week_cols = detect_week_columns(df)
    
    if not week_cols:
        raise ValueError("No valid week columns (YYYYWW format) found in dataset")
    
    logger.info(f"Found {len(week_cols)} week columns: {week_cols[0]} to {week_cols[-1]}")
    
    # Melt to long format
    df_long = df.melt(
        id_vars=['product_name'],
        value_vars=week_cols,
        var_name='week_code',
        value_name='stock_level'
    )
    
    # Clean numeric values
    df_long['stock_level'] = df_long['stock_level'].apply(clean_numeric_value)
    
    # Parse week codes to dates
    df_long['date'] = df_long['week_code'].apply(parse_week_code)
    
    # Remove rows with invalid dates
    df_long = df_long.dropna(subset=['date'])
    
    # Create product_id from product_name (slugified)
    df_long['product_id'] = df_long['product_name'].str.lower().str.replace(r'[^a-z0-9]+', '_', regex=True)
    
    # Sort by product and date
    df_long = df_long.sort_values(['product_id', 'date']).reset_index(drop=True)
    
    # Add derived features
    df_long['year'] = df_long['date'].dt.year
    df_long['week'] = df_long['date'].dt.isocalendar().week.astype(int)
    df_long['month'] = df_long['date'].dt.month
    
    # Calculate weekly change (proxy for demand/sales)
    df_long['stock_change'] = df_long.groupby('product_id')['stock_level'].diff()
    
    # Estimate units_sold as negative stock change (when stock decreases)
    # Positive changes indicate restocking
    df_long['units_sold'] = df_long['stock_change'].apply(lambda x: -x if x < 0 else 0)
    df_long['units_restocked'] = df_long['stock_change'].apply(lambda x: x if x > 0 else 0)
    
    logger.info(f"Transformed data: {len(df_long)} rows, {df_long['product_id'].nunique()} products")
    
    return df_long


def prepare_for_forecasting(
    df: pd.DataFrame,
    target_col: str = 'stock_level',
    date_col: str = 'date'
) -> pd.DataFrame:
    """
    Prepare the transformed data for the forecasting engine.
    Adds necessary features and ensures correct format.
    """
    d = df.copy()
    d[date_col] = pd.to_datetime(d[date_col])
    
    # Add calendar features
    d['day_of_week'] = d[date_col].dt.dayofweek
    d['day_of_month'] = d[date_col].dt.day
    d['week_of_year'] = d[date_col].dt.isocalendar().week.astype(int)
    d['is_weekend'] = (d['day_of_week'] >= 5).astype(int)
    d['quarter'] = d[date_col].dt.quarter
    
    # Add lag features per product
    for lag in [1, 2, 4, 8]:
        d[f'lag_{lag}'] = d.groupby('product_id')[target_col].shift(lag)
    
    # Rolling statistics per product
    for window in [4, 8, 12]:
        d[f'rolling_mean_{window}'] = d.groupby('product_id')[target_col].transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).mean()
        )
        d[f'rolling_std_{window}'] = d.groupby('product_id')[target_col].transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).std()
        )
    
    # Trend features
    d['trend'] = d.groupby('product_id').cumcount()
    
    return d


def get_product_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate summary statistics for each product.
    """
    summary = df.groupby('product_id').agg({
        'product_name': 'first',
        'stock_level': ['mean', 'std', 'min', 'max', 'last'],
        'units_sold': ['sum', 'mean'],
        'date': ['min', 'max', 'count']
    }).round(2)
    
    summary.columns = [
        'product_name', 
        'avg_stock', 'std_stock', 'min_stock', 'max_stock', 'current_stock',
        'total_sold', 'avg_weekly_sold',
        'first_date', 'last_date', 'n_weeks'
    ]
    
    # Calculate stock velocity (weeks until stockout at current rate)
    summary['weeks_to_stockout'] = (
        summary['current_stock'] / summary['avg_weekly_sold'].replace(0, np.nan)
    ).round(1)
    
    # Risk classification
    def classify_risk(row):
        if pd.isna(row['weeks_to_stockout']) or row['weeks_to_stockout'] > 12:
            return 'LOW'
        elif row['weeks_to_stockout'] > 6:
            return 'MEDIUM'
        elif row['weeks_to_stockout'] > 3:
            return 'HIGH'
        else:
            return 'CRITICAL'
    
    summary['risk_level'] = summary.apply(classify_risk, axis=1)
    
    return summary.reset_index()
