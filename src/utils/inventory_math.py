import numpy as np
import pandas as pd

def calculate_safety_stock(std_dev_demand: float, lead_time: float, service_level_z: float = 1.65) -> float:
    """
    Calculates Safety Stock.
    Formula: Z * std_dev_demand * sqrt(lead_time)
    
    Args:
        std_dev_demand (float): Standard deviation of daily demand.
        lead_time (float): Lead time in days.
        service_level_z (float): Z-score for desired service level (default 1.65 for 95%).
        
    Returns:
        float: Safety Stock quantity.
    """
    return service_level_z * std_dev_demand * np.sqrt(lead_time)

def calculate_reorder_point(avg_daily_demand: float, lead_time: float, safety_stock: float) -> float:
    """
    Calculates Reorder Point (ROP).
    Formula: (Avg Daily Demand * Lead Time) + Safety Stock
    
    Args:
        avg_daily_demand (float): Average daily demand.
        lead_time (float): Lead time in days.
        safety_stock (float): Safety stock quantity.
        
    Returns:
        float: Reorder Point.
    """
    return (avg_daily_demand * lead_time) + safety_stock

def optimize_inventory(df: pd.DataFrame, lead_time: int = 7) -> dict:
    """
    Calculates inventory metrics for a dataframe of demand history.
    Assumes DataFrame has a column named 'y' (from Prophet format) or 'units_sold'.
    
    Args:
        df (pd.DataFrame): DataFrame with demand data
        lead_time (int): Lead time in days (default 7)
        
    Returns:
        dict: Dictionary with inventory metrics
    """
    # Determine which column to use for demand
    if 'y' in df.columns:
        target_col = 'y'
    elif 'units_sold' in df.columns:
        target_col = 'units_sold'
    elif 'yhat' in df.columns:
        target_col = 'yhat'
    else:
        # Return default values if no suitable column found
        return {
            'average_demand': 0.0,
            'std_dev_demand': 0.0,
            'safety_stock': 0.0,
            'reorder_point': 0.0
        }
    
    # Calculate statistics
    avg_demand = float(df[target_col].mean())
    std_demand = float(df[target_col].std())
    
    # Calculate metrics
    ss = calculate_safety_stock(std_demand, lead_time)
    rop = calculate_reorder_point(avg_demand, lead_time, ss)
    
    return {
        'average_demand': avg_demand,
        'std_dev_demand': std_demand,
        'safety_stock': ss,
        'reorder_point': rop
    }
