import pandas as pd
import logging

def load_data(filepath: str) -> pd.DataFrame:
    """
    Loads the retail inventory dataset from a CSV file.
    
    Args:
        filepath (str): Path to the CSV file.
        
    Returns:
        pd.DataFrame: Loaded dataframe with parsed dates.
    """
    try:
        logging.info(f"Loading data from {filepath}...")
        df = pd.read_csv(filepath)
        
        # Standardize column names
        df.columns = [c.strip().lower().replace(' ', '_').replace('/', '_') for c in df.columns]
        
        # Parse dates
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            
        logging.info(f"Successfully loaded {len(df)} rows.")
        return df
    except Exception as e:
        logging.error(f"Error loading data: {e}")
        raise

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Performs basic data cleaning.
    
    Args:
        df (pd.DataFrame): Raw dataframe.
        
    Returns:
        pd.DataFrame: Cleaned dataframe.
    """
    # Drop duplicates
    df = df.drop_duplicates()
    
    # Fill missing values if any (simple strategy for now)
    # For numeric columns, fill with 0 or mean? 
    # Let's assume 0 for sales/inventory if missing, but check first.
    # For this MVP, we'll just drop rows with critical missing values
    df = df.dropna(subset=['store_id', 'product_id', 'date'])
    
    return df
